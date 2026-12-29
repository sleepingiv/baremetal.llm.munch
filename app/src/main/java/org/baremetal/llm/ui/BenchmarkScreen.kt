package org.baremetal.llm.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import org.baremetal.llm.AppViewModel
import org.baremetal.llm.data.acceleratorOpsText
import org.baremetal.llm.data.backendMismatchText
import org.baremetal.llm.data.cpuOpsText
import org.baremetal.llm.data.deviceClassText
import org.baremetal.llm.data.effectiveBackendText
import org.baremetal.llm.data.fallbackOpsText
import org.baremetal.llm.data.formatMillisC
import org.baremetal.llm.data.formatTimestamp
import org.baremetal.llm.data.fmtOpt
import org.baremetal.llm.data.isBackendSupported
import org.baremetal.llm.data.lastFallbackReasonText
import org.baremetal.llm.data.requestedBackendText
import org.baremetal.llm.data.resolveAffinityPreset
import org.baremetal.llm.data.thermalStatusName
import org.baremetal.llm.model.AppSettings
import org.baremetal.llm.model.AppUiState
import org.baremetal.llm.model.HistoryEntry
import java.util.Locale

@Composable
private fun ThermalSupplementary(entry: HistoryEntry) {
    Text(
        "Supplementary thermal (Android APIs, uncalibrated): " +
            "status ${thermalStatusName(entry.thermalStatusStart)} → ${thermalStatusName(entry.thermalStatusEnd)}; " +
            "battery ${formatMillisC(entry.batteryTempStartMc)} → ${formatMillisC(entry.batteryTempEndMc)}",
        style = MaterialTheme.typography.bodySmall,
        color = LocalBmllmPalette.current.metadata,
        modifier = Modifier.padding(top = 4.dp),
    )
}

@Composable
private fun ResultSummary(entry: HistoryEntry) {
    val palette = LocalBmllmPalette.current
    MetricRow("Prefill (mean)", "${fmtOpt(entry.meanPrefillTokS)} tok/s")
    MetricRow("Decode (mean)", "${fmtOpt(entry.meanDecodeTokS)} tok/s")
    MetricRow("TTFT (mean)", "${fmtOpt(entry.meanTtftMs)} ms")
    MetricRow("Measured runs", entry.runsCount.toString())
    MetricRow("Backend", entry.backend)
    MetricRow("Requested backend", entry.provenance.requestedBackendText())
    MetricRow("Effective backend", entry.provenance.effectiveBackendText())
    MetricRow("Device class", entry.provenance.deviceClassText())
    MetricRow("Accelerator ops", entry.provenance.acceleratorOpsText())
    MetricRow("CPU ops", entry.provenance.cpuOpsText())
    MetricRow("Fallback ops", entry.provenance.fallbackOpsText())
    MetricRow("Last fallback reason", entry.provenance.lastFallbackReasonText())
    backendMismatchText(entry.provenance)?.let { message ->
        Text(message, style = MaterialTheme.typography.bodySmall, color = palette.amber)
    }
    MetricRow("Quantization", entry.quantization)
    MetricRow(
        "Device / evidence",
        "${entry.device} · ${entry.evidence}" + if (entry.isEmulator) " (emulator)" else "",
    )
    ThermalSupplementary(entry)
    Text(
        "Schema-v1 record persisted in app-private storage (${entry.fileName}.json).",
        style = MaterialTheme.typography.labelSmall,
        color = palette.metadata,
        modifier = Modifier.padding(top = 2.dp),
    )
}

@Composable
fun BenchmarkScreen(vm: AppViewModel, state: AppUiState, settings: AppSettings, modifier: Modifier) {
    val bench = state.bench
    val palette = LocalBmllmPalette.current
    val affinity = resolveAffinityPreset(settings.affinityPreset)
    val jsonExport = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/json"),
    ) { uri -> if (uri != null) vm.completeExport(uri) }
    val csvExport = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("text/csv"),
    ) { uri -> if (uri != null) vm.completeExport(uri) }

    val configError = when {
        settings.promptTokens + settings.outputTokens > settings.contextLen ->
            "Prompt tokens + output tokens (${settings.promptTokens + settings.outputTokens}) exceed context length (${settings.contextLen}). Adjust before running."
        !isBackendSupported(settings.backend, state.backendCapabilities.backends) ->
            "Unsupported backend (supported: ${state.backendCapabilities.backends.joinToString(", ")})"
        else -> null
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                "Benchmark",
                style = MaterialTheme.typography.headlineSmall,
                modifier = Modifier.weight(1f),
            )
            StatusBadge(
                state.engineStatus.modeLabel,
                if (state.engineStatus.nativeAvailable) palette.primary else palette.amber,
            )
        }
        Text(
            "Headless schema-v1 runs (ui_enabled = false). No UI updates occur while a run is executing.",
            style = MaterialTheme.typography.bodySmall,
            color = palette.metadata,
        )
        Text(
            "Model: ${state.chat.selectedModel ?: "none"} · backend ${settings.backend} · ${affinity.label} (0x${affinity.coreMask.toString(16).uppercase(Locale.US)})",
            style = MaterialTheme.typography.labelMedium,
            color = palette.primary,
            modifier = Modifier.padding(top = 4.dp),
        )

        if (!state.engineStatus.nativeAvailable) {
            InfoBanner(
                message = "Native benchmark engine (.so) is not packaged in this build. " +
                    "Configure runs here, then compile locally with Android NDK to execute measured SM8250-AC benchmarks.",
                accentColor = palette.amber,
            )
        }

        SectionCard("SM8250-AC core affinity", accentColor = palette.gpu) {
            AffinityPresetSelector(
                selectedId = settings.affinityPreset,
                onSelect = { presetId ->
                    vm.updateSettings { it.copy(affinityPreset = presetId) }
                },
                enabled = !bench.running && !state.chat.generating,
            )
        }

        SectionCard("Configuration") {
            val locked = bench.running
            StepperRow(
                "Prompt tokens",
                settings.promptTokens.toString(),
                { vm.updateSettings { it.copy(promptTokens = (it.promptTokens - 4).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(promptTokens = (it.promptTokens + 4).coerceAtMost(2048)) } },
                enabled = !locked,
                tagPrefix = "bench_prompt_tokens",
            )
            StepperRow(
                "Output tokens",
                settings.outputTokens.toString(),
                { vm.updateSettings { it.copy(outputTokens = (it.outputTokens - 8).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(outputTokens = (it.outputTokens + 8).coerceAtMost(1024)) } },
                enabled = !locked,
                tagPrefix = "bench_output_tokens",
            )
            StepperRow(
                "Context length",
                settings.contextLen.toString(),
                { vm.updateSettings { it.copy(contextLen = (it.contextLen - 128).coerceAtLeast(64)) } },
                { vm.updateSettings { it.copy(contextLen = (it.contextLen + 128).coerceAtMost(8192)) } },
                enabled = !locked,
                tagPrefix = "bench_context_len",
            )
            StepperRow(
                "Workers",
                settings.workers.toString(),
                { vm.updateSettings { it.copy(workers = (it.workers - 1).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(workers = (it.workers + 1).coerceAtMost(16)) } },
                enabled = !locked,
                tagPrefix = "bench_workers",
            )
            StepperRow(
                "Measured runs",
                settings.measuredRuns.toString(),
                { vm.updateSettings { it.copy(measuredRuns = (it.measuredRuns - 1).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(measuredRuns = (it.measuredRuns + 1).coerceAtMost(50)) } },
                enabled = !locked,
                tagPrefix = "bench_measured_runs",
            )
            StepperRow(
                "Warm-up runs",
                settings.warmupRuns.toString(),
                { vm.updateSettings { it.copy(warmupRuns = (it.warmupRuns - 1).coerceAtLeast(0)) } },
                { vm.updateSettings { it.copy(warmupRuns = (it.warmupRuns + 1).coerceAtMost(10)) } },
                enabled = !locked,
                tagPrefix = "bench_warmup_runs",
            )
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "Stop at EOS (off = fixed work)",
                    modifier = Modifier.weight(1f),
                    style = MaterialTheme.typography.bodyMedium,
                )
                Switch(
                    checked = settings.stopAtEos,
                    onCheckedChange = { checked ->
                        vm.updateSettings { it.copy(stopAtEos = checked) }
                    },
                    enabled = !locked,
                    modifier = Modifier
                        .testTag("bench_stop_at_eos_switch")
                        .semantics { contentDescription = "Stop at EOS toggle" },
                )
            }
            Text(
                "Sampling: temp ${String.format(Locale.US, "%.2f", settings.temperature)} · " +
                    "k=${settings.topK} · p=${String.format(Locale.US, "%.2f", settings.topP)} · " +
                    "seed ${settings.seed}",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                modifier = Modifier.padding(top = 2.dp),
            )
        }

        state.settingsError?.let { ErrorBanner(it, onDismiss = vm::dismissSettingsMessage) }
        state.settingsNotice?.let { WarningBanner(it) }
        configError?.let { WarningBanner(it) }

        Row(
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier.padding(vertical = 6.dp),
        ) {
            Button(
                onClick = vm::runBenchmark,
                enabled = !bench.running && !state.chat.generating && !state.chat.loadingModel &&
                    state.chat.selectedModel != null && configError == null,
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .testTag("run_benchmark_button")
                    .semantics { contentDescription = "Run benchmark" },
            ) { Text("Run benchmark") }
            OutlinedButton(
                onClick = vm::cancelBenchmark,
                enabled = bench.running,
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .testTag("cancel_benchmark_button")
                    .semantics { contentDescription = "Cancel benchmark" },
            ) { Text("Cancel") }
        }
        if (bench.running) {
            LinearProgressIndicator(
                modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp),
                color = palette.primary,
                trackColor = palette.track,
            )
        }
        bench.status?.let {
            Text(it, style = MaterialTheme.typography.bodySmall, color = palette.primary)
        }
        bench.error?.let { error ->
            ErrorBanner(error, onDismiss = vm::dismissBenchError)
        }
        bench.exportMessage?.let {
            val failed = it.startsWith("Export failed")
            Text(
                it,
                style = MaterialTheme.typography.bodySmall,
                color = if (failed) palette.error else palette.primary,
                modifier = Modifier.padding(vertical = 2.dp),
            )
        }
        bench.lastEntry?.let { entry ->
            SectionCard("Last result") {
                Text(entry.summary, style = MaterialTheme.typography.bodySmall)
                ResultSummary(entry)
            }
        }

        Spacer(Modifier.height(6.dp))
        Text("Results history", style = MaterialTheme.typography.titleMedium)
        Text(
            "Persisted as schema-v1 JSON in app-private storage.",
            style = MaterialTheme.typography.labelSmall,
            color = palette.metadata,
        )
        if (bench.history.isEmpty()) {
            Text(
                "No benchmark results yet.",
                style = MaterialTheme.typography.bodySmall,
                color = palette.metadata,
                modifier = Modifier.padding(top = 4.dp),
            )
        }
        bench.history.forEach { entry ->
            val stamp = formatTimestamp(entry.timestampMs)
            SectionCard(stamp) {
                Text(entry.summary, style = MaterialTheme.typography.bodySmall)
                ResultSummary(entry)
                Spacer(Modifier.height(6.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick = {
                            val name = vm.prepareExport(entry, csv = false)
                            jsonExport.launch(name)
                        },
                        shape = RoundedCornerShape(6.dp),
                        modifier = Modifier
                            .heightIn(min = 48.dp)
                            .testTag("export_json_button")
                            .semantics {
                                contentDescription = "Export result from $stamp as JSON"
                            },
                    ) { Text("Export JSON") }
                    OutlinedButton(
                        onClick = {
                            val name = vm.prepareExport(entry, csv = true)
                            csvExport.launch(name)
                        },
                        shape = RoundedCornerShape(6.dp),
                        modifier = Modifier
                            .heightIn(min = 48.dp)
                            .testTag("export_csv_button")
                            .semantics {
                                contentDescription = "Export result from $stamp as CSV"
                            },
                    ) { Text("Export CSV") }
                }
            }
        }
        Text(
            "Export uses Storage Access Framework with byte-for-byte readback verification; zero storage permissions are requested.",
            style = MaterialTheme.typography.labelSmall,
            color = palette.metadata,
            modifier = Modifier.padding(top = 4.dp, bottom = 10.dp),
        )
    }
}
