package org.baremetal.llm.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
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
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import org.baremetal.llm.AppViewModel
import org.baremetal.llm.BuildConfig
import org.baremetal.llm.data.ModelLicenses
import org.baremetal.llm.model.AppSettings
import org.baremetal.llm.model.AppUiState
import org.baremetal.llm.model.ModelLoadProgress
import java.util.Locale

@Composable
private fun LicenseAssetDialog(asset: String, onDismiss: () -> Unit) {
    val context = LocalContext.current
    val text = remember(asset) { ModelLicenses.readAsset(context, asset) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(asset, style = MaterialTheme.typography.titleMedium) },
        text = {
            Box(
                modifier = Modifier
                    .heightIn(max = 420.dp)
                    .verticalScroll(rememberScrollState()),
            ) {
                SelectionContainer { Text(text, style = MaterialTheme.typography.bodySmall) }
            }
        },
        confirmButton = {
            TextButton(
                onClick = onDismiss,
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .testTag("close_license_asset_button")
                    .semantics { contentDescription = "Close licence dialog" },
            ) { Text("Close") }
        },
    )
}

@Composable
private fun ThemeSelector(vm: AppViewModel, settings: AppSettings) {
    val palette = LocalBmllmPalette.current
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        listOf("dark" to "AMOLED Dark", "light" to "Light", "system" to "System").forEach { (mode, label) ->
            val selected = settings.themeMode == mode
            FilterChip(
                selected = selected,
                onClick = { vm.updateSettings { it.copy(themeMode = mode) } },
                label = { Text(label, style = MaterialTheme.typography.labelMedium) },
                shape = RoundedCornerShape(6.dp),
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .testTag("theme_chip_$mode")
                    .semantics {
                        contentDescription = "$label theme" + if (selected) ", selected" else ""
                    },
                colors = FilterChipDefaults.filterChipColors(
                    selectedContainerColor = palette.primary.copy(alpha = 0.14f),
                    selectedLabelColor = palette.primary,
                    labelColor = palette.metadata,
                ),
            )
        }
    }
}

@Composable
fun SettingsScreen(vm: AppViewModel, state: AppUiState, settings: AppSettings, modifier: Modifier) {
    val palette = LocalBmllmPalette.current
    val busy = state.chat.generating || state.bench.running
    val modelMaxSeq = state.chat.modelInfo?.maxSeqLen
    var licenseAsset by remember { mutableStateOf<String?>(null) }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Text("Settings", style = MaterialTheme.typography.headlineSmall)
        Text(
            "Every setting changes runtime behaviour. Invalid values are rejected transactionally.",
            style = MaterialTheme.typography.bodySmall,
            color = palette.metadata,
            modifier = Modifier.padding(bottom = 4.dp),
        )
        state.settingsError?.let { ErrorBanner(it, onDismiss = vm::dismissSettingsMessage) }
        state.settingsNotice?.let { WarningBanner(it) }

        SectionCard("Appearance") {
            ThemeSelector(vm, settings)
            Text(
                "AMOLED Dark uses a true-black #000000 canvas tuned for the POCO F4 E4 AMOLED panel.",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                modifier = Modifier.padding(top = 4.dp),
            )
        }

        SectionCard("SM8250-AC core affinity", accentColor = palette.gpu) {
            AffinityPresetSelector(
                selectedId = settings.affinityPreset,
                onSelect = { presetId ->
                    vm.updateSettings { it.copy(affinityPreset = presetId) }
                },
                enabled = !busy,
            )
            Text(
                "Applied via POSIX sched_setaffinity inside libmunch_engine.so (non-root safe).",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                modifier = Modifier.padding(top = 4.dp),
            )
        }

        SectionCard("Sampling & generation") {
            StepperRow(
                "Temperature (0 = greedy)",
                String.format(Locale.US, "%.2f", settings.temperature),
                { vm.updateSettings { it.copy(temperature = (it.temperature - 0.05f).coerceAtLeast(0f)) } },
                { vm.updateSettings { it.copy(temperature = (it.temperature + 0.05f).coerceAtMost(2f)) } },
                hint = "Applies to next generation; no session rebuild",
                tagPrefix = "set_temperature",
            )
            StepperRow(
                "Top-k (0 = disabled)",
                settings.topK.toString(),
                { vm.updateSettings { it.copy(topK = (it.topK - 1).coerceAtLeast(0)) } },
                { vm.updateSettings { it.copy(topK = (it.topK + 1).coerceAtMost(500)) } },
                tagPrefix = "set_topk",
            )
            StepperRow(
                "Top-p (1.0 = disabled)",
                String.format(Locale.US, "%.2f", settings.topP),
                { vm.updateSettings { it.copy(topP = (it.topP - 0.05f).coerceAtLeast(0.05f)) } },
                { vm.updateSettings { it.copy(topP = (it.topP + 0.05f).coerceAtMost(1f)) } },
                tagPrefix = "set_topp",
            )
            StepperRow(
                "Seed",
                settings.seed.toString(),
                { vm.updateSettings { it.copy(seed = (it.seed - 1).coerceAtLeast(0)) } },
                { vm.updateSettings { it.copy(seed = it.seed + 1) } },
                tagPrefix = "set_seed",
            )
            StepperRow(
                "Max generated tokens",
                settings.maxNewTokens.toString(),
                { vm.updateSettings { it.copy(maxNewTokens = (it.maxNewTokens - 16).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(maxNewTokens = (it.maxNewTokens + 16).coerceAtMost(2048)) } },
                hint = if (modelMaxSeq != null) "Model max_seq_len $modelMaxSeq" else null,
                tagPrefix = "set_max_tokens",
            )
            if (state.chat.modelInfo?.qwen35 == true) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Thinking", style = MaterialTheme.typography.bodyMedium)
                        Text(
                            "Qwen3.5 reasons before answering; applies from the next message.",
                            style = MaterialTheme.typography.labelSmall,
                            color = palette.metadata,
                        )
                    }
                    Switch(
                        checked = settings.thinking,
                        onCheckedChange = { checked ->
                            vm.updateSettings { it.copy(thinking = checked) }
                        },
                        enabled = !state.chat.generating,
                        modifier = Modifier
                            .testTag("set_thinking_switch")
                            .semantics { contentDescription = "Thinking mode toggle" },
                    )
                }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Template history", style = MaterialTheme.typography.bodyMedium)
                        Text(
                            "Keep earlier replies as answer-only chat template text.",
                            style = MaterialTheme.typography.labelSmall,
                            color = palette.metadata,
                        )
                    }
                    Switch(
                        checked = settings.templateHistory,
                        onCheckedChange = { checked ->
                            vm.updateSettings { it.copy(templateHistory = checked) }
                        },
                        enabled = !state.chat.generating,
                        modifier = Modifier
                            .testTag("set_template_history_switch")
                            .semantics { contentDescription = "Template history toggle" },
                    )
                }
            }
        }

        SectionCard("Session (context / workers / backend)") {
            StepperRow(
                "Context length",
                settings.contextLen.toString(),
                { vm.updateSettings { it.copy(contextLen = (it.contextLen - 128).coerceAtLeast(64)) } },
                { vm.updateSettings { it.copy(contextLen = (it.contextLen + 128).coerceAtMost(8192)) } },
                hint = if (modelMaxSeq != null) "Model max_seq_len $modelMaxSeq" else "Clamped to model max_seq_len",
                tagPrefix = "set_context_len",
            )
            StepperRow(
                "Threads / workers",
                settings.workers.toString(),
                { vm.updateSettings { it.copy(workers = (it.workers - 1).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(workers = (it.workers + 1).coerceAtMost(16)) } },
                tagPrefix = "set_workers",
            )
            Spacer(Modifier.height(4.dp))
            Text("Backend", style = MaterialTheme.typography.bodyMedium)
            Spacer(Modifier.height(4.dp))
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                state.backendCapabilities.backends.forEach { backend ->
                    val selected = settings.backend == backend
                    FilterChip(
                        selected = selected,
                        onClick = { vm.updateSettings { it.copy(backend = backend) } },
                        label = { Text(backend, style = MaterialTheme.typography.labelMedium) },
                        shape = RoundedCornerShape(6.dp),
                        modifier = Modifier
                            .heightIn(min = 48.dp)
                            .testTag("backend_chip_$backend")
                            .semantics {
                                contentDescription = "$backend backend" + if (selected) ", selected" else ""
                            },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = palette.primary.copy(alpha = 0.14f),
                            selectedLabelColor = palette.primary,
                            labelColor = palette.metadata,
                        ),
                    )
                }
            }
            if (state.chat.sessionRebuildNeeded) {
                WarningBanner(
                    "Session rebuild needed: active ${state.chat.activeBackend.ifEmpty { "N/A" }} · " +
                        "${state.chat.activeWorkers} workers · ctx ${state.chat.activeContextLen}.",
                    actionLabel = "Rebuild now",
                    onAction = vm::rebuildSessionNow,
                )
            } else if (state.chat.sessionReady) {
                Text(
                    "Active session: ${state.chat.activeBackend} · ${state.chat.activeWorkers} workers · ctx ${state.chat.activeContextLen}.",
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.primary,
                )
            }
        }

        SectionCard("Benchmark defaults") {
            StepperRow(
                "Prompt tokens",
                settings.promptTokens.toString(),
                { vm.updateSettings { it.copy(promptTokens = (it.promptTokens - 4).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(promptTokens = (it.promptTokens + 4).coerceAtMost(2048)) } },
                enabled = !busy,
                tagPrefix = "set_prompt_tokens",
            )
            StepperRow(
                "Output tokens",
                settings.outputTokens.toString(),
                { vm.updateSettings { it.copy(outputTokens = (it.outputTokens - 8).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(outputTokens = (it.outputTokens + 8).coerceAtMost(1024)) } },
                enabled = !busy,
                tagPrefix = "set_output_tokens",
            )
            StepperRow(
                "Warm-up runs",
                settings.warmupRuns.toString(),
                { vm.updateSettings { it.copy(warmupRuns = (it.warmupRuns - 1).coerceAtLeast(0)) } },
                { vm.updateSettings { it.copy(warmupRuns = (it.warmupRuns + 1).coerceAtMost(10)) } },
                enabled = !busy,
                tagPrefix = "set_warmup_runs",
            )
            StepperRow(
                "Measured runs",
                settings.measuredRuns.toString(),
                { vm.updateSettings { it.copy(measuredRuns = (it.measuredRuns - 1).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(measuredRuns = (it.measuredRuns + 1).coerceAtMost(50)) } },
                enabled = !busy,
                tagPrefix = "set_measured_runs",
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
                    enabled = !busy,
                    modifier = Modifier
                        .testTag("set_stop_at_eos_switch")
                        .semantics { contentDescription = "Stop at EOS toggle" },
                )
            }
        }

        SectionCard("Model directory") {
            SelectionContainer {
                Text(vm.modelsDirPath(), style = MaterialTheme.typography.labelSmall)
            }
            Spacer(Modifier.height(6.dp))
            ImportModelButton(vm, enabled = !busy && !state.chat.loadingModel)
            if (state.chat.loadingModel) {
                Spacer(Modifier.height(6.dp))
                ModelLoadProgressCard(
                    modelName = state.chat.selectedModel,
                    progress = state.chat.loadProgress ?: ModelLoadProgress(
                        stage = "Loading GGUF model",
                        detail = "Preparing model file…",
                        progress = null,
                    ),
                )
            }
            Spacer(Modifier.height(6.dp))
            state.chat.models.forEach { model ->
                Text(
                    "${model.name} · ${fmtBytes(model.sizeBytes)}" +
                        if (model.name == state.chat.selectedModel) " (selected)" else "",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            if (state.chat.models.isEmpty()) {
                Text(
                    "No models imported yet.",
                    style = MaterialTheme.typography.bodySmall,
                    color = palette.metadata,
                )
            }
            Text(
                "Uses the Android Storage Access Framework picker into app-private filesDir/models. " +
                    "Zero storage or INTERNET permissions declared.",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                modifier = Modifier.padding(top = 4.dp),
            )
        }

        SectionCard("About & licences") {
            Text(
                "baremetal.llm ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE}) · " +
                    "POCO F4 (${BuildConfig.TARGET_DEVICE_CODENAME} / ${BuildConfig.TARGET_SOC}) · " +
                    "Apache-2.0 · applicationId ${BuildConfig.APPLICATION_ID} · zero INTERNET permission.",
                style = MaterialTheme.typography.bodySmall,
            )
            Spacer(Modifier.height(6.dp))
            listOf(
                "LICENSE" to "Project LICENSE (Apache-2.0)",
                "NOTICE" to "Project NOTICE",
                "THIRD_PARTY_NOTICES.txt" to "Third-party notices",
                "SPLEEN-LICENSE.txt" to "Spleen font notice",
                "model-licenses.json" to "Model licences",
            ).forEach { (asset, label) ->
                OutlinedButton(
                    onClick = { licenseAsset = asset },
                    shape = RoundedCornerShape(6.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 48.dp)
                        .padding(vertical = 2.dp)
                        .testTag("license_button_${asset.lowercase(Locale.US).replace(Regex("[^a-z0-9]+"), "_")}")
                        .semantics { contentDescription = "Open $label" },
                ) { Text(label) }
            }
        }
        Spacer(Modifier.height(10.dp))
        licenseAsset?.let { asset ->
            LicenseAssetDialog(asset = asset, onDismiss = { licenseAsset = null })
        }
    }
}
