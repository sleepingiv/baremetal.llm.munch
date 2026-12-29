package org.baremetal.llm.data

import android.app.ActivityManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import org.baremetal.llm.engine.BenchRunner
import org.baremetal.llm.model.ClusterReading
import org.baremetal.llm.model.CpuCore
import org.baremetal.llm.model.SocHardwareProfile
import org.baremetal.llm.model.VulkanCapabilities
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale

/**
 * Non-root, read-only Android hardware prober tailored for Snapdragon 870
 * (SM8250-AC) on POCO F4 ("munch"). Never modifies governors or clocks, never
 * fabricates unavailable sensors, and reports emulator/restricted reads honestly.
 */
object HardwareProbe {
    private val SM8250_PRIME_MAX_KHZ = 3_187_200L // ~3.20 GHz Kryo 585 Prime (A77)
    private val SM8250_GOLD_MAX_KHZ = 2_419_200L // ~2.42 GHz Kryo 585 Gold (A77)
    private val SM8250_SILVER_MAX_KHZ = 1_804_800L // ~1.80 GHz Kryo 585 Silver (A55)

    private fun readFirstLine(path: String): String? = try {
        val f = File(path)
        if (f.isFile && f.canRead()) f.useLines { it.firstOrNull()?.trim() } else null
    } catch (_: Throwable) {
        null
    }

    private fun readCpuInfoText(): String = readFirstFileText("/proc/cpuinfo")

    private fun readFirstFileText(path: String): String = try {
        val f = File(path)
        if (f.isFile && f.canRead()) f.readText() else ""
    } catch (_: Throwable) {
        ""
    }

    private fun readSystemProperty(key: String): String? = try {
        val cls = Class.forName("android.os.SystemProperties")
        val method = cls.getMethod("get", String::class.java, String::class.java)
        (method.invoke(null, key, "") as? String)?.trim()?.takeIf { it.isNotEmpty() }
    } catch (_: Throwable) {
        null
    }

    fun probeCpuCores(): List<CpuCore> {
        val cores = mutableListOf<CpuCore>()
        val cpuRoot = File("/sys/devices/system/cpu")
        val count = try {
            val ids = cpuRoot.listFiles { f -> f.isDirectory && f.name.matches(Regex("cpu[0-9]+")) }
                ?.mapNotNull { it.name.removePrefix("cpu").toIntOrNull() }
                ?.sorted()
            if (!ids.isNullOrEmpty()) ids else (0 until Runtime.getRuntime().availableProcessors()).toList()
        } catch (_: Throwable) {
            (0 until Runtime.getRuntime().availableProcessors()).toList()
        }

        for (id in count) {
            val onlineText = readFirstLine("/sys/devices/system/cpu/cpu$id/online")
            val online = onlineText == null || onlineText == "1"
            val curKhz = readFirstLine("/sys/devices/system/cpu/cpu$id/cpufreq/scaling_cur_freq")?.toLongOrNull()
            val policy = readFirstLine("/sys/devices/system/cpu/cpu$id/cpufreq/scaling_governor")
            cores += CpuCore(id = id, online = online, curKhz = curKhz, policy = policy)
        }
        return cores
    }

    /**
     * Reads per-core frequencies as a JSON payload matching `NativeBridge.nativeMetrics`
     * when no native `.so` is loaded. Unmeasured engine fields stay null (`N/A`).
     */
    fun buildFallbackMetricsJson(cpus: List<CpuCore>): String {
        val cpuArr = JSONArray()
        cpus.forEach { c ->
            cpuArr.put(
                JSONObject()
                    .put("id", c.id)
                    .put("online", c.online)
                    .put("cur_khz", c.curKhz ?: JSONObject.NULL)
                    .put("policy", c.policy ?: JSONObject.NULL),
            )
        }
        return JSONObject()
            .put("session_active", false)
            .put("backend", "")
            .put("workers", 0)
            .put("position", 0)
            .put("context_len", 0)
            .put("inference", JSONObject())
            .put("memory", JSONObject())
            .put("cpus", cpuArr)
            .toString()
    }

    fun probeVulkan(context: Context): VulkanCapabilities {
        val pm = context.packageManager
        val supported = pm.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL)
        if (!supported) {
            return VulkanCapabilities(
                supported = false,
                summary = "Vulkan hardware feature not reported",
            )
        }
        val levelInfo = pm.systemAvailableFeatures.firstOrNull {
            it.name == PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL
        }
        val versionInfo = pm.systemAvailableFeatures.firstOrNull {
            it.name == PackageManager.FEATURE_VULKAN_HARDWARE_VERSION
        }
        val level = levelInfo?.version ?: -1
        val rawVersion = versionInfo?.version ?: -1
        val apiLabel = if (rawVersion > 0) {
            val major = (rawVersion shr 22) and 0x3FF
            val minor = (rawVersion shr 12) and 0x3FF
            val patch = rawVersion and 0xFFF
            "Vulkan $major.$minor.$patch"
        } else {
            "Vulkan (version N/A)"
        }
        val computeReady = level >= 0 && rawVersion >= (1 shl 22) or (1 shl 12) // >= 1.1
        return VulkanCapabilities(
            supported = true,
            hardwareLevel = level,
            apiVersionRaw = rawVersion,
            apiVersionLabel = apiLabel,
            computeReady = computeReady,
            summary = "$apiLabel · level $level" + if (computeReady) " (compute ready)" else "",
        )
    }

    private fun aggregateClusters(cores: List<CpuCore>, isSm8250: Boolean): List<ClusterReading> {
        if (isSm8250 || cores.size == 8) {
            val silver = cores.filter { it.id in 0..3 }
            val gold = cores.filter { it.id in 4..6 }
            val prime = cores.filter { it.id == 7 }
            fun reading(
                id: String,
                title: String,
                subtitle: String,
                bucket: List<CpuCore>,
                defaultMax: Long,
            ): ClusterReading {
                val maxObserved = bucket.mapNotNull { c ->
                    readFirstLine("/sys/devices/system/cpu/cpu${c.id}/cpufreq/cpuinfo_max_freq")?.toLongOrNull()
                }.maxOrNull() ?: defaultMax
                val curMax = bucket.filter { it.online }.mapNotNull { it.curKhz }.maxOrNull()
                return ClusterReading(
                    id = id,
                    title = title,
                    subtitle = subtitle,
                    coreIds = bucket.map { it.id },
                    maxNominalKhz = maxObserved,
                    curKhz = curMax,
                    onlineCount = bucket.count { it.online },
                    totalCount = bucket.size.coerceAtLeast(1),
                )
            }
            return listOf(
                reading("prime", "Prime", "1× A77 · CPU 7", prime, SM8250_PRIME_MAX_KHZ),
                reading("gold", "Gold", "3× A77 · CPU 4–6", gold, SM8250_GOLD_MAX_KHZ),
                reading("silver", "Silver", "4× A55 · CPU 0–3", silver, SM8250_SILVER_MAX_KHZ),
            )
        }
        // Generic non-8-core fallback (emulator / other devices)
        val firstHalf = cores.take((cores.size / 2).coerceAtLeast(1))
        val secondHalf = cores.drop(firstHalf.size)
        val groups = mutableListOf(
            ClusterReading(
                id = "cluster_0",
                title = "Cluster 0",
                subtitle = "${firstHalf.size}× cores",
                coreIds = firstHalf.map { it.id },
                maxNominalKhz = 2_000_000L,
                curKhz = firstHalf.filter { it.online }.mapNotNull { it.curKhz }.maxOrNull(),
                onlineCount = firstHalf.count { it.online },
                totalCount = firstHalf.size.coerceAtLeast(1),
            ),
        )
        if (secondHalf.isNotEmpty()) {
            groups += ClusterReading(
                id = "cluster_1",
                title = "Cluster 1",
                subtitle = "${secondHalf.size}× cores",
                coreIds = secondHalf.map { it.id },
                maxNominalKhz = 2_800_000L,
                curKhz = secondHalf.filter { it.online }.mapNotNull { it.curKhz }.maxOrNull(),
                onlineCount = secondHalf.count { it.online },
                totalCount = secondHalf.size.coerceAtLeast(1),
            )
        }
        return groups
    }

    fun probeSoc(context: Context, cpus: List<CpuCore> = probeCpuCores()): SocHardwareProfile {
        val boardPlatform = readSystemProperty("ro.board.platform")
            ?: Build.HARDWARE.lowercase(Locale.US)
        val device = Build.DEVICE.lowercase(Locale.US)
        val socModel = socModelSafe()
        val isSm8250 = boardPlatform.contains("kona", ignoreCase = true) ||
            boardPlatform.contains("sm8250", ignoreCase = true) ||
            device == "munch" ||
            device == "alioth" ||
            socModel.contains("SM8250", ignoreCase = true) ||
            socModel.contains("870", ignoreCase = true)

        val emulator = BenchRunner.isEmulator()
        val socLabel = when {
            isSm8250 -> "Snapdragon 870 (SM8250-AC)"
            emulator -> "Emulated Android CPU"
            else -> socModel.ifBlank { "${Build.HARDWARE} (${Build.BOARD})" }
        }

        val cpuInfo = readCpuInfoText().lowercase(Locale.US)
        val hasDotProd = cpuInfo.contains("asimddp")
        val hasFp16 = cpuInfo.contains("fphp") || cpuInfo.contains("asimdhp")

        val memInfo = ActivityManager.MemoryInfo()
        val am = context.getSystemService(ActivityManager::class.java)
        val (totalRam, availRam) = try {
            am.getMemoryInfo(memInfo)
            memInfo.totalMem to memInfo.availMem
        } catch (_: Throwable) {
            null to null
        }

        val dspDetail = if (isSm8250) {
            "Hexagon 698 (HVX) detected on SM8250-AC, but non-root Android apps cannot load unsigned DSP firmware without Qualcomm QNN runtime."
        } else {
            "Direct DSP execution requires vendor QNN runtime or root access; unavailable on stock non-root Android."
        }

        return SocHardwareProfile(
            socLabel = socLabel,
            boardPlatform = boardPlatform,
            deviceCodename = Build.DEVICE,
            abiList = Build.SUPPORTED_ABIS.toList(),
            coreCount = cpus.size,
            isSm8250Family = isSm8250,
            isEmulator = emulator,
            totalRamBytes = totalRam,
            availRamBytes = availRam,
            hasNeonDotProdHint = hasDotProd,
            hasFp16Hint = hasFp16,
            vulkan = probeVulkan(context),
            clusters = aggregateClusters(cpus, isSm8250),
            dspStatus = "UNAVAILABLE",
            dspDetail = dspDetail,
        )
    }

    private fun socModelSafe(): String = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        Build.SOC_MODEL ?: ""
    } else {
        ""
    }
}
