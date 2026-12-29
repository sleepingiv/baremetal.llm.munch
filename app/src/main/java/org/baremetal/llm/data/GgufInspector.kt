package org.baremetal.llm.data

import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.DataInputStream
import java.io.EOFException
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/**
 * Pure-Kotlin GGUF v2/v3 header reader used when the native inference library
 * is not packaged in the APK. Reads real metadata, architecture parameters,
 * embedded license fields, and computes a streaming SHA-256 without loading
 * model weights into RAM.
 */
object GgufInspector {
    private const val GGUF_MAGIC = 0x46554747 // "GGUF" little-endian
    private const val MAX_STRING_BYTES = 1 * 1024 * 1024 // 1 MiB safety cap
    private const val MAX_ARRAY_SKIP = 1_000_000L

    private fun readU32(inp: DataInputStream, buf: ByteArray): Long {
        inp.readFully(buf, 0, 4)
        return ByteBuffer.wrap(buf, 0, 4).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xFFFF_FFFFL
    }

    private fun readU64(inp: DataInputStream, buf: ByteArray): Long {
        inp.readFully(buf, 0, 8)
        return ByteBuffer.wrap(buf, 0, 8).order(ByteOrder.LITTLE_ENDIAN).long
    }

    private fun skipFully(inp: DataInputStream, bytes: Long) {
        var remaining = bytes
        while (remaining > 0L) {
            val skipped = inp.skip(remaining)
            if (skipped > 0L) {
                remaining -= skipped
            } else {
                if (inp.read() == -1) throw EOFException("Unexpected EOF skipping GGUF field")
                remaining -= 1L
            }
        }
    }

    private fun readString(inp: DataInputStream, buf: ByteArray, keep: Boolean = true): String? {
        val len = readU64(inp, buf)
        if (len < 0L || len > MAX_STRING_BYTES) {
            if (len < 0L) throw IllegalStateException("Corrupt GGUF string length")
            skipFully(inp, len)
            return null
        }
        val intLen = len.toInt()
        if (!keep) {
            skipFully(inp, len)
            return null
        }
        val out = ByteArray(intLen)
        inp.readFully(out)
        return String(out, Charsets.UTF_8)
    }

    private fun scalarByteSize(type: Int): Int = when (type) {
        0, 1, 7 -> 1 // u8, i8, bool
        2, 3 -> 2 // u16, i16
        4, 5, 6 -> 4 // u32, i32, f32
        10, 11, 12 -> 8 // u64, i64, f64
        else -> throw IllegalStateException("Unsupported GGUF scalar value type $type")
    }

    private fun readScalarAsAny(inp: DataInputStream, buf: ByteArray, type: Int): Any? = when (type) {
        0 -> inp.readUnsignedByte()
        1 -> inp.readByte().toInt()
        2 -> {
            inp.readFully(buf, 0, 2)
            ByteBuffer.wrap(buf, 0, 2).order(ByteOrder.LITTLE_ENDIAN).short.toInt() and 0xFFFF
        }
        3 -> {
            inp.readFully(buf, 0, 2)
            ByteBuffer.wrap(buf, 0, 2).order(ByteOrder.LITTLE_ENDIAN).short.toInt()
        }
        4 -> readU32(inp, buf)
        5 -> {
            inp.readFully(buf, 0, 4)
            ByteBuffer.wrap(buf, 0, 4).order(ByteOrder.LITTLE_ENDIAN).int
        }
        6 -> {
            inp.readFully(buf, 0, 4)
            ByteBuffer.wrap(buf, 0, 4).order(ByteOrder.LITTLE_ENDIAN).float
        }
        7 -> inp.readUnsignedByte() != 0
        8 -> readString(inp, buf, keep = true)
        10, 11 -> readU64(inp, buf)
        12 -> {
            inp.readFully(buf, 0, 8)
            ByteBuffer.wrap(buf, 0, 8).order(ByteOrder.LITTLE_ENDIAN).double
        }
        else -> throw IllegalStateException("Unsupported GGUF value type $type")
    }

    private fun skipValue(inp: DataInputStream, buf: ByteArray, type: Int) {
        if (type == 8) {
            readString(inp, buf, keep = false)
            return
        }
        if (type == 9) {
            val elemType = readU32(inp, buf).toInt()
            val count = readU64(inp, buf)
            if (count < 0L || count > MAX_ARRAY_SKIP) {
                throw IllegalStateException("Unsupported GGUF array length $count")
            }
            if (elemType == 8) {
                for (i in 0L until count) readString(inp, buf, keep = false)
            } else if (elemType == 9) {
                for (i in 0L until count) skipValue(inp, buf, 9)
            } else {
                skipFully(inp, count * scalarByteSize(elemType).toLong())
            }
            return
        }
        skipFully(inp, scalarByteSize(type).toLong())
    }

    private fun quantLabelFromFileType(fileType: Int?, fileName: String): String {
        val fromType = when (fileType) {
            0 -> "F32"
            1 -> "F16"
            2 -> "Q4_0"
            3 -> "Q4_1"
            7 -> "Q8_0"
            8 -> "Q8_1"
            10 -> "Q2_K"
            11 -> "Q3_K_S"
            12 -> "Q3_K_M"
            13 -> "Q3_K_L"
            14 -> "Q4_K_S"
            15 -> "Q4_K_M"
            16 -> "Q5_K_S"
            17 -> "Q5_K_M"
            18 -> "Q6_K"
            19 -> "IQ2_XXS"
            30 -> "BF16"
            36 -> "TQ1_0"
            37 -> "TQ2_0"
            else -> null
        }
        if (fromType != null) return fromType
        val upper = fileName.uppercase()
        val known = listOf("Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "Q4_0", "Q4_1", "Q3_K", "Q2_K", "TQ1_0", "BF16", "F16", "F32")
        return known.firstOrNull { upper.contains(it) } ?: "unknown"
    }

    private fun computeSha256(file: File): String? = try {
        val digest = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                digest.update(buffer, 0, read)
            }
        }
        digest.digest().joinToString("") { "%02x".format(it) }
    } catch (_: Throwable) {
        null
    }

    fun inspectToJson(path: String): String {
        val t0 = System.nanoTime()
        val file = File(path)
        if (!file.isFile) {
            throw IllegalArgumentException("Model file not found: $path")
        }
        val kv = LinkedHashMap<String, Any?>()
        var version = 0L
        var tensorCount = 0L
        var vocabCount = 0

        DataInputStream(BufferedInputStream(FileInputStream(file), 64 * 1024)).use { inp ->
            val buf = ByteArray(8)
            val magic = readU32(inp, buf).toInt()
            if (magic != GGUF_MAGIC) {
                throw IllegalStateException("File is not a valid GGUF model (bad magic header)")
            }
            version = readU32(inp, buf)
            if (version !in 2L..3L) {
                throw IllegalStateException("Unsupported GGUF version $version (expected v2 or v3)")
            }
            tensorCount = readU64(inp, buf)
            val kvCount = readU64(inp, buf)
            val cappedKv = kvCount.coerceIn(0L, 4096L)

            for (i in 0L until cappedKv) {
                val key = readString(inp, buf, keep = true) ?: continue
                val valueType = readU32(inp, buf).toInt()
                if (valueType == 9) {
                    val elemType = readU32(inp, buf).toInt()
                    val count = readU64(inp, buf)
                    if (key == "tokenizer.ggml.tokens") {
                        vocabCount = count.coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
                    }
                    if (count < 0L || count > MAX_ARRAY_SKIP) break
                    if (elemType == 8) {
                        for (j in 0L until count) readString(inp, buf, keep = false)
                    } else if (elemType == 9) {
                        for (j in 0L until count) skipValue(inp, buf, 9)
                    } else {
                        skipFully(inp, count * scalarByteSize(elemType).toLong())
                    }
                } else {
                    val value = readScalarAsAny(inp, buf, valueType)
                    kv[key] = value
                }
            }
        }

        val arch = (kv["general.architecture"] as? String)?.trim().orEmpty().ifEmpty { "unknown" }
        val fileType = (kv["general.file_type"] as? Number)?.toInt()
        val dim = (kv["$arch.embedding_length"] as? Number)?.toInt() ?: 0
        val hiddenDim = (kv["$arch.feed_forward_length"] as? Number)?.toInt() ?: 0
        val nLayers = (kv["$arch.block_count"] as? Number)?.toInt() ?: 0
        val nHeads = (kv["$arch.attention.head_count"] as? Number)?.toInt() ?: 0
        val nKvHeads = (kv["$arch.attention.head_count_kv"] as? Number)?.toInt() ?: nHeads
        val maxSeqLen = ((kv["$arch.context_length"] as? Number)?.toInt() ?: 512).coerceAtLeast(1)
        val bos = (kv["tokenizer.ggml.bos_token_id"] as? Number)?.toInt()
        val eos = (kv["tokenizer.ggml.eos_token_id"] as? Number)?.toInt()
        val addBos = (kv["tokenizer.ggml.add_bos_token"] as? Boolean) ?: false
        val licenseName = (kv["general.license.name"] as? String)
            ?: (kv["general.license"] as? String)
        val licenseLink = kv["general.license.link"] as? String
        val chatTemplateRaw = kv["tokenizer.chat_template"] as? String
        val chatTemplate = when {
            chatTemplateRaw == null -> "raw"
            chatTemplateRaw.contains("<|im_start|>") -> "chatml"
            chatTemplateRaw.contains("<|start_header_id|>") -> "llama3"
            chatTemplateRaw.contains("[INST]") -> "mistral"
            else -> "embedded"
        }
        val qwen35 = arch.contains("qwen35", ignoreCase = true) ||
            file.name.contains("qwen3.5", ignoreCase = true) ||
            file.name.contains("qwen35", ignoreCase = true)

        val sha256 = computeSha256(file)
        val loadNs = (System.nanoTime() - t0).coerceAtLeast(0L)

        val cfg = JSONObject()
            .put("dim", dim)
            .put("hidden_dim", hiddenDim)
            .put("n_layers", nLayers)
            .put("n_heads", nHeads)
            .put("n_kv_heads", nKvHeads)
            .put("max_seq_len", maxSeqLen)

        return JSONObject()
            .put("name", file.name)
            .put("path", file.absolutePath)
            .put("architecture", arch)
            .put("gguf_version", version)
            .put("tensor_count", tensorCount)
            .put("quantization", quantLabelFromFileType(fileType, file.name))
            .put("vocab_size", vocabCount)
            .put("bos", bos ?: JSONObject.NULL)
            .put("eos", eos ?: JSONObject.NULL)
            .put("add_bos", addBos)
            .put("weight_bytes", file.length())
            .put("file_bytes", file.length())
            .put("load_ns", loadNs)
            .put("sha256", sha256 ?: JSONObject.NULL)
            .put("license_name", licenseName ?: JSONObject.NULL)
            .put("license_link", licenseLink ?: JSONObject.NULL)
            .put("chat_template", chatTemplate)
            .put("qwen35", qwen35)
            .put("config", cfg)
            .toString()
    }
}
