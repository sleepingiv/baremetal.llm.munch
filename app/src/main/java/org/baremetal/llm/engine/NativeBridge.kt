package org.baremetal.llm.engine

import org.baremetal.llm.BuildConfig
import org.baremetal.llm.data.GgufInspector
import org.baremetal.llm.data.HardwareProbe
import org.baremetal.llm.model.EngineRuntimeStatus
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicLong

/**
 * JNI surface implemented by either `platform/android` (`libbmllm_android.so`)
 * or the bundled NDK C++ engine (`libmunch_engine.so`). When neither native
 * library is packaged in the APK (e.g., cloud builds without NDK), the bridge
 * never crashes with UnsatisfiedLinkError: it serves real GGUF header metadata
 * and real read-only sysfs CPU metrics while honestly refusing inference.
 */
object NativeBridge {
    interface TokenCallback {
        fun onToken(
            tokenId: Int,
            piece: String,
            ttftNs: Long,
            prefillTokens: Int,
            prefillNs: Long,
            decodeTokens: Int,
            decodeNs: Long,
            position: Int,
        )

        fun onTokenPart(
            tokenId: Int,
            piece: String,
            kind: Int,
            ttftNs: Long,
            prefillTokens: Int,
            prefillNs: Long,
            decodeTokens: Int,
            decodeNs: Long,
            position: Int,
        )
    }

    const val PART_REASONING = 1
    const val PART_END_OF_REASONING = 2

    interface ThermalProvider {
        fun batteryTempMillicelsius(): Int
    }

    private val nextFallbackHandle = AtomicLong(1L)
    private val fallbackModels = ConcurrentHashMap<Long, String>() // handle -> infoJson
    private val fallbackSessions = ConcurrentHashMap<Long, FallbackSession>()

    private data class FallbackSession(
        val modelHandle: Long,
        val contextLen: Int,
        val workers: Int,
        val backend: String,
    )

    val loadedLibraryName: String? = run {
        for (candidate in listOf("bmllm_android", "munch_engine")) {
            val loaded = try {
                System.loadLibrary(candidate)
                true
            } catch (_: UnsatisfiedLinkError) {
                false
            }
            if (loaded) return@run candidate
        }
        null
    }

    val isNativeLoaded: Boolean = loadedLibraryName != null

    fun runtimeStatus(): EngineRuntimeStatus = when (loadedLibraryName) {
        "bmllm_android" -> EngineRuntimeStatus(
            loadedLibrary = "libbmllm_android.so",
            nativeAvailable = true,
            modeLabel = "RUST-JNI",
            detail = "Native Rust inference engine loaded (libbmllm_android.so).",
        )
        "munch_engine" -> EngineRuntimeStatus(
            loadedLibrary = "libmunch_engine.so",
            nativeAvailable = true,
            modeLabel = "NDK-CPP",
            detail = "NDK C++ NEON/Vulkan engine loaded (libmunch_engine.so).",
        )
        else -> EngineRuntimeStatus(
            loadedLibrary = null,
            nativeAvailable = false,
            modeLabel = "INSPECT-ONLY",
            detail = if (BuildConfig.NATIVE_CMAKE_ENABLED) {
                "Native library failed to load on this ABI."
            } else {
                "Built without Android NDK/CMake in this container. GGUF inspection and real hardware telemetry are active; compile locally with NDK to enable libmunch_engine.so."
            },
        )
    }

    @JvmStatic
    private external fun nativeOpenModel(path: String): Long

    @JvmStatic
    private external fun nativeOpenModelWithBackend(path: String, backend: String): Long

    @JvmStatic
    private external fun nativeFreeModel(handle: Long)

    @JvmStatic
    private external fun nativeModelInfo(handle: Long): String

    @JvmStatic
    private external fun nativeBackendCapabilities(): String

    @JvmStatic
    private external fun nativeTokenize(handle: Long, text: String, addBos: Boolean): IntArray

    @JvmStatic
    private external fun nativeCreateSession(
        model: Long,
        contextLen: Int,
        workers: Int,
        backend: String,
    ): Long

    @JvmStatic
    private external fun nativeFreeSession(handle: Long)

    @JvmStatic
    private external fun nativeGenerate(
        session: Long,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        seed: Long,
        stopAtEos: Boolean,
        callback: TokenCallback,
    ): String

    @JvmStatic
    private external fun nativeCancel(handle: Long)

    @JvmStatic
    private external fun nativeSetThinking(handle: Long, enabled: Boolean)

    @JvmStatic
    private external fun nativeGetThinking(handle: Long): Boolean

    @JvmStatic
    private external fun nativeSetTemplateHistory(handle: Long, enabled: Boolean)

    @JvmStatic
    private external fun nativeGetTemplateHistory(handle: Long): Boolean

    @JvmStatic
    private external fun nativeReset(handle: Long)

    @JvmStatic
    private external fun nativeStats(handle: Long): String

    @JvmStatic
    private external fun nativeMetrics(handle: Long): String

    @JvmStatic
    private external fun nativeRunBenchmark(
        model: Long,
        contextLen: Int,
        workers: Int,
        backend: String,
        promptTokens: Int,
        outputTokens: Int,
        warmupRuns: Int,
        measuredRuns: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        seed: Long,
        stopAtEos: Boolean,
        thermal: ThermalProvider,
        deviceLabel: String,
        hardwareVariant: String,
        firmware: String,
        isEmulator: Boolean,
        systemAvailableBytes: Long,
    ): String

    @JvmStatic
    private external fun nativeCancelBenchmark()

    // Safe optional hook implemented only by libmunch_engine.so
    @JvmStatic
    private external fun nativeSetAffinityMask(mask: Long)

    // ------------------------------------------------------------------ safe public wrappers

    fun setAffinityMask(mask: Long) {
        if (loadedLibraryName == "munch_engine") {
            runCatching { nativeSetAffinityMask(mask) }
        }
    }

    fun openModelWithBackend(path: String, backend: String): Long {
        if (isNativeLoaded) {
            return nativeOpenModelWithBackend(path, backend)
        }
        val infoJson = GgufInspector.inspectToJson(path)
        val handle = nextFallbackHandle.getAndIncrement()
        fallbackModels[handle] = infoJson
        return handle
    }

    fun freeModel(handle: Long) {
        if (isNativeLoaded) {
            nativeFreeModel(handle)
        } else {
            fallbackModels.remove(handle)
        }
    }

    fun modelInfo(handle: Long): String {
        if (isNativeLoaded) {
            return nativeModelInfo(handle)
        }
        return fallbackModels[handle]
            ?: throw IllegalStateException("Model handle $handle is not loaded")
    }

    fun backendCapabilities(): String {
        if (isNativeLoaded) {
            return nativeBackendCapabilities()
        }
        return JSONObject()
            .put("backends", JSONArray().put("aarch64").put("vulkan").put("scalar"))
            .put("accelerator_device_class", JSONObject.NULL)
            .toString()
    }

    fun createSession(model: Long, contextLen: Int, workers: Int, backend: String): Long {
        if (isNativeLoaded) {
            return nativeCreateSession(model, contextLen, workers, backend)
        }
        if (!fallbackModels.containsKey(model)) {
            throw IllegalStateException("Cannot create session for unknown model handle $model")
        }
        val handle = nextFallbackHandle.getAndIncrement()
        fallbackSessions[handle] = FallbackSession(model, contextLen, workers, backend)
        return handle
    }

    fun freeSession(handle: Long) {
        if (isNativeLoaded) {
            nativeFreeSession(handle)
        } else {
            fallbackSessions.remove(handle)
        }
    }

    fun generate(
        session: Long,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        seed: Long,
        stopAtEos: Boolean,
        callback: TokenCallback,
    ): String {
        if (isNativeLoaded) {
            return nativeGenerate(
                session, prompt, maxTokens, temperature, topK, topP, seed, stopAtEos, callback,
            )
        }
        throw IllegalStateException(
            "Native inference engine (.so) is not packaged in this build. " +
                "Build locally with Android NDK + CMake to enable libmunch_engine.so (NEON/Vulkan) " +
                "or drop libbmllm_android.so into app/src/main/jniLibs/arm64-v8a/.",
        )
    }

    fun cancel(handle: Long) {
        if (isNativeLoaded) {
            nativeCancel(handle)
        }
    }

    fun setThinking(handle: Long, enabled: Boolean) {
        if (isNativeLoaded) {
            nativeSetThinking(handle, enabled)
        }
    }

    fun setTemplateHistory(handle: Long, enabled: Boolean) {
        if (isNativeLoaded) {
            nativeSetTemplateHistory(handle, enabled)
        }
    }

    fun reset(handle: Long) {
        if (isNativeLoaded) {
            nativeReset(handle)
        }
    }

    fun stats(handle: Long): String {
        if (isNativeLoaded) {
            return nativeStats(handle)
        }
        val session = fallbackSessions[handle]
        return JSONObject()
            .put("backend", session?.backend ?: "aarch64")
            .put("position", 0)
            .put("context_len", session?.contextLen ?: 0)
            .put("kv_cache_bytes", 0L)
            .put("scratch_bytes", 0L)
            .put("weight_bytes", 0L)
            .toString()
    }

    fun metrics(handle: Long): String {
        if (isNativeLoaded) {
            return nativeMetrics(handle)
        }
        return HardwareProbe.buildFallbackMetricsJson(HardwareProbe.probeCpuCores())
    }

    fun runBenchmark(
        model: Long,
        contextLen: Int,
        workers: Int,
        backend: String,
        promptTokens: Int,
        outputTokens: Int,
        warmupRuns: Int,
        measuredRuns: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        seed: Long,
        stopAtEos: Boolean,
        thermal: ThermalProvider,
        deviceLabel: String,
        hardwareVariant: String,
        firmware: String,
        isEmulator: Boolean,
        systemAvailableBytes: Long,
    ): String {
        if (isNativeLoaded) {
            return nativeRunBenchmark(
                model, contextLen, workers, backend, promptTokens, outputTokens,
                warmupRuns, measuredRuns, temperature, topK, topP, seed, stopAtEos,
                thermal, deviceLabel, hardwareVariant, firmware, isEmulator, systemAvailableBytes,
            )
        }
        throw IllegalStateException(
            "Native benchmark engine (.so) is not packaged in this build. " +
                "Compile locally with Android NDK + CMake to run NEON/Vulkan benchmarks on hardware.",
        )
    }

    fun cancelBenchmark() {
        if (isNativeLoaded) {
            nativeCancelBenchmark()
        }
    }
}
