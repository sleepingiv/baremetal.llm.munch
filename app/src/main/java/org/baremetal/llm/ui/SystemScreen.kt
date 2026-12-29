package org.baremetal.llm.ui

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import org.baremetal.llm.AppViewModel
import org.baremetal.llm.BuildConfig
import org.baremetal.llm.data.acceleratorOpsText
import org.baremetal.llm.data.backendMismatchText
import org.baremetal.llm.data.cpuFrequencyDisplay
import org.baremetal.llm.data.cpuOpsText
import org.baremetal.llm.data.deviceClassText
import org.baremetal.llm.data.effectiveBackendText
import org.baremetal.llm.data.fallbackOpsText
import org.baremetal.llm.data.formatMillisC
import org.baremetal.llm.data.formatTimestamp
import org.baremetal.llm.data.fmtOpt
import org.baremetal.llm.data.fmtOptLong
import org.baremetal.llm.data.lastFallbackReasonText
import org.baremetal.llm.data.requestedBackendText
import org.baremetal.llm.data.resolveAffinityPreset
import org.baremetal.llm.data.thermalStatusLabel
import org.baremetal.llm.engine.BenchRunner
import org.baremetal.llm.model.AppSettings
import org.baremetal.llm.model.AppUiState
import org.baremetal.llm.model.ExecutionProvenance
import java.util.Locale

@Composable
fun SystemScreen(vm: AppViewModel, state: AppUiState, settings: AppSettings, modifier: Modifier) {
    val palette = LocalBmllmPalette.current
    val system = state.system
    val snapshot = system.metrics
    val soc = system.socProfile
    val active = snapshot?.sessionActive == true
    val inference = snapshot?.inference
    val memory = snapshot?.memory
    val isEmulator = remember { BenchRunner.isEmulator() }
    val affinity = resolveAffinityPreset(settings.affinityPreset)

    LaunchedEffect(Unit) {
        while (isActive) {
            vm.refreshTelemetry()
            delay(750)
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .testTag("system_telemetry_scroll")
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.Bottom,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text("SoC Telemetry", style = MaterialTheme.typography.headlineSmall)
                Text(
                    soc?.let { "${it.socLabel} · ${it.deviceCodename}" } ?: "Probing hardware…",
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.primary,
                )
            }
            Text(
                system.lastUpdatedMs?.let { "upd ${formatTimestamp(it)}" } ?: "waiting…",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
            )
        }
        Spacer(Modifier.height(4.dp))
        system.error?.let { ErrorBanner(it, onDismiss = vm::dismissSystemError) }

        // ----------------------------------------------------------- SM8250-AC Cluster Gauges
        if (soc != null && soc.clusters.isNotEmpty()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 4.dp)
                    .testTag("cluster_gauge_row"),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                soc.clusters.forEach { cluster ->
                    val accent = when (cluster.id) {
                        "prime" -> palette.amber
                        "gold" -> palette.primary
                        else -> palette.gpu
                    }
                    ClusterArcGauge(
                        title = cluster.title,
                        subtitle = cluster.subtitle,
                        curKhz = cluster.curKhz,
                        maxKhz = cluster.maxNominalKhz,
                        accentColor = accent,
                        isUnavailable = isEmulator || soc.isEmulator,
                        onlineCount = cluster.onlineCount,
                        totalCount = cluster.totalCount,
                        modifier = Modifier.weight(1f),
                    )
                }
            }
        }

        // ----------------------------------------------------------- Compute Unit Matrix
        SectionCard("Compute unit matrix", accentColor = palette.gpu) {
            val cpuHint = buildString {
                if (soc?.hasNeonDotProdHint == true) append("NEON+DotProd")
                else append("ARMv8 baseline")
                if (soc?.hasFp16Hint == true) append(" · FP16")
                append(" · ${soc?.coreCount ?: 0} cores")
            }
            ComputeUnitRow(
                unitLabel = "CPU",
                hardwareName = if (soc?.isSm8250Family == true) "Kryo 585 (1+3+4)" else soc?.socLabel ?: "Host CPU",
                statusLabel = if (state.engineStatus.nativeAvailable) "ACTIVE" else "PROBE",
                statusColor = palette.primary,
                detail = "$cpuHint · Affinity ${affinity.label} (0x${affinity.coreMask.toString(16).uppercase(Locale.US)})",
            )
            Spacer(Modifier.height(6.dp))
            val runtimeIsa = snapshot?.isa
            val caps = state.backendCapabilities
            val asimdOn = runtimeIsa?.asimd ?: caps.asimd ?: (soc?.abiList?.contains("arm64-v8a") == true && state.engineStatus.nativeAvailable)
            val dotprodOn = runtimeIsa?.dotprod ?: caps.dotprod ?: soc?.hasNeonDotProdHint ?: false
            val fp16On = runtimeIsa?.fp16 ?: caps.fp16 ?: soc?.hasFp16Hint ?: false
            val fphpOn = runtimeIsa?.fphp ?: caps.fphp
            val isaSource = runtimeIsa?.hwcapSource ?: caps.hwcapSource ?: "cpuinfo hint"
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .testTag("isa_badges_row"),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                StatusBadge(
                    text = if (asimdOn) "ASIMD ✓" else "ASIMD —",
                    color = if (asimdOn) palette.primary else palette.metadata,
                )
                StatusBadge(
                    text = if (dotprodOn) "DOTPROD ✓" else "DOTPROD —",
                    color = if (dotprodOn) palette.primary else palette.amber,
                )
                StatusBadge(
                    text = if (fp16On) "FP16 ✓" else "FP16 —",
                    color = if (fp16On) palette.gpu else palette.metadata,
                )
                if (fphpOn != null) {
                    StatusBadge(
                        text = if (fphpOn) "FPHP ✓" else "FPHP —",
                        color = if (fphpOn) palette.gpu else palette.metadata,
                    )
                }
            }
            Text(
                "ISA probe source: $isaSource" +
                    if (!state.engineStatus.nativeAvailable) " (inspect-only build)" else "",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                modifier = Modifier.padding(top = 3.dp),
            )
            Spacer(Modifier.height(6.dp))
            val vk = soc?.vulkan
            ComputeUnitRow(
                unitLabel = "GPU",
                hardwareName = if (soc?.isSm8250Family == true) "Adreno 650" else "Vulkan GPU",
                statusLabel = when {
                    vk?.computeReady == true -> "VULKAN READY"
                    vk?.supported == true -> "VK ${vk.apiVersionLabel}"
                    else -> "UNAVAILABLE"
                },
                statusColor = if (vk?.supported == true) palette.gpu else palette.metadata,
                detail = vk?.summary ?: "Probing Vulkan loader capabilities…",
            )
            Spacer(Modifier.height(6.dp))
            ComputeUnitRow(
                unitLabel = "DSP",
                hardwareName = if (soc?.isSm8250Family == true) "Hexagon 698 (HVX)" else "Vendor DSP",
                statusLabel = (soc?.dspStatus ?: "UNAVAILABLE").uppercase(Locale.US),
                statusColor = palette.amber,
                detail = soc?.dspDetail ?: "Non-root Android cannot execute unsigned DSP firmware without vendor QNN runtime.",
            )
        }

        // ----------------------------------------------------------- Thermal Gauge
        SectionCard("Thermal & platform headroom", accentColor = palette.amber) {
            ThermalGaugeBar(
                thermalStatus = system.thermalStatus,
                batteryTempMc = system.batteryTempMc,
            )
            Spacer(Modifier.height(6.dp))
            MetricRow(
                "Thermal status",
                thermalStatusLabel(system.thermalStatus),
                hint = "PowerManager.getCurrentThermalStatus()",
            )
            MetricRow(
                "Battery temperature",
                formatMillisC(system.batteryTempMc),
                hint = "BatteryManager sticky intent (supplementary, uncalibrated)",
            )
            MetricRow(
                "Device RAM (available / total)",
                if (soc?.availRamBytes != null && soc.totalRamBytes != null) {
                    "${fmtBytes(soc.availRamBytes)} / ${fmtBytes(soc.totalRamBytes)}"
                } else {
                    "N/A"
                },
            )
        }

        // ----------------------------------------------------------- App Build & Engine Runtime
        SectionCard("App build & engine runtime") {
            MetricRow(
                "Engine mode",
                state.engineStatus.modeLabel,
                valueColor = if (state.engineStatus.nativeAvailable) palette.primary else palette.amber,
                hint = state.engineStatus.detail,
            )
            MetricRow("Loaded library", state.engineStatus.loadedLibrary ?: "none")
            MetricRow("Version", "${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})")
            MetricRow("Target profile", "${BuildConfig.TARGET_DEVICE_CODENAME} · ${BuildConfig.TARGET_SOC}")
            MetricRow("ABIs", soc?.abiList?.joinToString(", ")?.ifEmpty { "N/A" } ?: "N/A")
            MetricRow("Git commit", "${BuildConfig.GIT_COMMIT_SHORT} (${if (BuildConfig.GIT_DIRTY) "dirty" else "clean"})")
        }

        // ----------------------------------------------------------- Inference Performance
        SectionCard("Inference performance") {
            val sessionAvailable = active
            MetricRow("Prefill", if (sessionAvailable) "${fmtOpt(inference?.prefillTokS)} tok/s" else "N/A")
            MetricRow("Decode (engine compute)", if (sessionAvailable) "${fmtOpt(inference?.decodeTokS)} tok/s" else "N/A")
            MetricRow(
                "End-to-end throughput",
                if (sessionAvailable) "${fmtOpt(inference?.e2eTokS)} tok/s" else "N/A",
                hint = "not measured on Android; N/A rather than estimated",
            )
            MetricRow("Time to first token", if (sessionAvailable) "${fmtOpt(inference?.ttftMs)} ms" else "N/A")
            MetricRow("ITL median", if (sessionAvailable) "${fmtOpt(inference?.itlP50Ms)} ms" else "N/A")
            MetricRow("ITL p95", if (sessionAvailable) "${fmtOpt(inference?.itlP95Ms)} ms" else "N/A")
            MetricRow("Generated tokens", if (sessionAvailable) inference?.generatedTokens?.toString() ?: "N/A" else "N/A")
            MetricRow(
                "Context",
                if (sessionAvailable) "${inference?.contextUsed ?: 0} / ${inference?.contextLimit ?: 0}" else "N/A",
            )
            MetricRow(
                "Configured workers",
                if (sessionAvailable) inference?.activeWorkers?.toString() ?: "N/A" else "N/A",
            )
        }

        // ----------------------------------------------------------- Provenance
        SectionCard("Execution provenance (what really ran)") {
            val provenance = snapshot?.provenance ?: ExecutionProvenance()
            val kernelPath = provenance.activeKernelPath ?: snapshot?.activeKernelPath
            val poolMode = provenance.poolMode ?: snapshot?.poolMode ?: state.backendCapabilities.poolMode
            val kernelColor = when {
                kernelPath == null -> palette.metadata
                kernelPath.contains("SDOT", ignoreCase = true) ||
                    kernelPath.contains("ASIMD", ignoreCase = true) -> palette.primary
                kernelPath.contains("scalar", ignoreCase = true) -> palette.amber
                else -> MaterialTheme.colorScheme.onSurface
            }
            MetricRow("Requested backend", provenance.requestedBackendText())
            MetricRow("Effective backend", provenance.effectiveBackendText())
            MetricRow(
                "Active kernel path",
                kernelPath ?: "N/A",
                valueColor = kernelColor,
                hint = if (kernelPath != null && kernelPath.contains("scalar", ignoreCase = true)) {
                    "fallback scalar loop active (no DotProd/ASIMD dispatch)"
                } else {
                    "dominant projection kernel compiled & dispatched at runtime"
                },
            )
            MetricRow(
                "Worker pool mode",
                if (poolMode != null) "$poolMode · 0x${affinity.coreMask.toString(16).uppercase(Locale.US)}" else "N/A",
                hint = "calling thread executes chunk 0; bounded yield spin before sleep",
            )
            MetricRow(
                "ISA probe source",
                provenance.hwcapSource ?: snapshot?.isa?.hwcapSource ?: state.backendCapabilities.hwcapSource ?: "N/A",
            )
            MetricRow(
                "Device class",
                provenance.deviceClassText(),
                hint = "adapter device_class(); never inferred from a backend name",
            )
            MetricRow("Accelerator ops", provenance.acceleratorOpsText())
            MetricRow("CPU ops", provenance.cpuOpsText())
            MetricRow("Fallback ops", provenance.fallbackOpsText())
            MetricRow("Last fallback reason", provenance.lastFallbackReasonText())
            backendMismatchText(provenance)?.let { message ->
                Text(
                    message,
                    style = MaterialTheme.typography.bodySmall,
                    color = palette.amber,
                    modifier = Modifier.padding(top = 4.dp),
                )
            }
            if (!provenance.present) {
                Text(
                    "execution_provenance was not reported by a live engine run; values are shown as unknown rather than assumed.",
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.metadata,
                    modifier = Modifier.padding(top = 4.dp),
                )
            }
        }

        // ----------------------------------------------------------- Sparkline
        SectionCard("Decode throughput sparkline") {
            Sparkline(
                values = system.decodeHistory,
                label = "Decode throughput",
                modifier = Modifier.padding(vertical = 2.dp),
            )
            val latest = system.decodeHistory.lastOrNull()
            Text(
                if (latest != null) {
                    "${system.decodeHistory.size} measured sample(s) · latest ${fmtOpt(latest)} tok/s"
                } else {
                    "No measured samples yet — empty until tokens have actually been generated."
                },
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                modifier = Modifier.padding(top = 4.dp),
            )
        }

        // ----------------------------------------------------------- Memory
        SectionCard("Memory breakdown (engine-managed)") {
            MetricRow("Engine heap current (CountingAlloc)", fmtOptLong(memory?.engineCurrentBytes))
            MetricRow("Engine heap peak (CountingAlloc)", fmtOptLong(memory?.enginePeakBytes))
            MetricRow("Resident weights", fmtOptLong(memory?.weightsBytes))
            MetricRow("KV cache", fmtOptLong(memory?.kvCacheBytes))
            MetricRow("Activation / scratch", fmtOptLong(memory?.scratchBytes))
            MetricRow("Heap free", fmtOptLong(memory?.heapFreeBytes))
            MetricRow("Heap total", fmtOptLong(memory?.heapTotalBytes))
        }

        SectionCard("Android process memory (separate)") {
            MetricRow(
                "process RSS (not comparable)",
                fmtOptLong(system.processRssBytes),
                hint = "Android process resident set from /proc/self/statm; separate from engine heap metrics.",
            )
        }

        // ----------------------------------------------------------- Per-core freq
        SectionCard("Per-core frequency (read-only sysfs)") {
            val cpus = snapshot?.cpus.orEmpty()
            if (cpus.isEmpty()) {
                MetricRow("CPU frequencies", "N/A", hint = "cpufreq sysfs not readable")
            } else {
                cpus.forEach { core ->
                    val policy = core.policy ?: "policy N/A"
                    val display = cpuFrequencyDisplay(core.curKhz, isEmulator)
                    MetricRow(
                        "CPU ${core.id} · $policy" + if (!core.online) " (offline)" else "",
                        display.value,
                        hint = display.reason,
                    )
                }
            }
            Text(
                "Read-only from /sys/devices/system/cpu/*/cpufreq/scaling_cur_freq; governors are never changed. " +
                    "Emulator values and readings below 100 MHz display as N/A.",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                modifier = Modifier.padding(top = 4.dp),
            )
        }

        // ----------------------------------------------------------- Worker config
        SectionCard("Worker & affinity configuration") {
            MetricRow("Affinity preset", "${affinity.label} (${affinity.coresLabel})")
            MetricRow("POSIX core mask", "0x${affinity.coreMask.toString(16).uppercase(Locale.US)}")
            MetricRow("Session configured workers", if (active) snapshot?.workers?.toString() ?: "N/A" else "N/A")
            MetricRow("Configured workers (settings)", settings.workers.toString())
            MetricRow("Active backend", if (active) snapshot?.backend?.ifEmpty { "N/A" } ?: "N/A" else "N/A")
            MetricRow("Configured backend", settings.backend)
            MetricRow("Session context", if (active) "${snapshot?.contextLen ?: 0} tokens" else "N/A")
            MetricRow("Model", state.chat.selectedModel ?: "N/A")
        }
        Spacer(Modifier.height(8.dp))
    }
}
