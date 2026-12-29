package org.baremetal.llm.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch
import org.baremetal.llm.AppViewModel
import org.baremetal.llm.data.fmtOpt
import org.baremetal.llm.data.resolveAffinityPreset
import org.baremetal.llm.model.AppSettings
import org.baremetal.llm.model.AppUiState
import org.baremetal.llm.model.ChatMessage
import java.util.Locale

@Composable
private fun ModelPicker(vm: AppViewModel, state: AppUiState, enabled: Boolean) {
    val chat = state.chat
    val palette = LocalBmllmPalette.current
    var expanded by remember { mutableStateOf(false) }
    Box(modifier = Modifier.widthIn(max = 260.dp)) {
        OutlinedButton(
            onClick = { expanded = true },
            enabled = enabled && chat.models.isNotEmpty(),
            shape = RoundedCornerShape(6.dp),
            border = BorderStroke(1.dp, palette.borderBright),
            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 48.dp)
                .testTag("model_picker_button")
                .semantics { contentDescription = "Selected model: ${chat.selectedModel ?: "none"}. Change model" },
        ) {
            Text(
                chat.selectedModel ?: "No model",
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                style = MaterialTheme.typography.labelLarge,
                modifier = Modifier.weight(1f),
            )
            Text(" ▾", color = palette.primary)
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            chat.models.forEach { model ->
                DropdownMenuItem(
                    text = { Text("${model.name} (${fmtBytes(model.sizeBytes)})") },
                    onClick = {
                        expanded = false
                        vm.selectModel(model.name)
                    },
                )
            }
        }
    }
}

@Composable
private fun ReasoningBlock(text: String, streaming: Boolean) {
    val palette = LocalBmllmPalette.current
    var expanded by remember { mutableStateOf(false) }
    val open = streaming || expanded
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 48.dp)
            .clickable(enabled = !streaming) { expanded = !expanded }
            .padding(vertical = 4.dp)
            .semantics {
                contentDescription = if (open) "Reasoning, expanded" else "Reasoning, collapsed; tap to expand"
            },
        verticalArrangement = Arrangement.Center,
    ) {
        Text(
            when {
                streaming -> "THINKING…"
                open -> "REASONING ▾"
                else -> "REASONING ▸ (${text.length} chars)"
            },
            style = MaterialTheme.typography.labelSmall,
            color = palette.metadata,
        )
        if (open) {
            Spacer(Modifier.height(4.dp))
            Text(
                text.trim(),
                style = MaterialTheme.typography.bodySmall,
                color = palette.metadata,
                fontStyle = FontStyle.Italic,
            )
        }
    }
}

@Composable
private fun MessageBubble(message: ChatMessage, streaming: Boolean = false) {
    val palette = LocalBmllmPalette.current
    val isUser = message.role == "user"
    val unsent = message.unsent
    val accent = when {
        unsent -> palette.metadata
        isUser -> palette.amber
        !message.label.isNullOrEmpty() -> palette.amber
        else -> palette.primary
    }
    val header = when {
        unsent -> "YOU · NOT SENT (CANCELLED)"
        isUser -> "YOU"
        streaming -> "ASSISTANT · STREAMING"
        !message.label.isNullOrEmpty() -> "ASSISTANT · ${message.label}"
        else -> "ASSISTANT"
    }
    Surface(
        color = palette.card,
        border = BorderStroke(1.dp, if (isUser) palette.borderBright else palette.border),
        shape = RoundedCornerShape(8.dp),
        modifier = Modifier
            .fillMaxWidth()
            .semantics(mergeDescendants = false) {
                contentDescription = when {
                    unsent -> "Your message (cancelled during prompt, not sent)"
                    isUser -> "Your message"
                    else -> "Assistant message"
                }
            },
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Text(
                header,
                style = MaterialTheme.typography.labelSmall,
                color = accent,
                fontWeight = FontWeight.SemiBold,
            )
            Spacer(Modifier.height(4.dp))
            val reasoning = message.reasoning
            if (!reasoning.isNullOrEmpty()) {
                ReasoningBlock(reasoning, streaming = streaming && message.text.isEmpty())
            }
            SelectionContainer {
                Text(
                    if (streaming && message.text.isEmpty()) {
                        if (reasoning.isNullOrEmpty()) "▌" else ""
                    } else {
                        message.text
                    },
                    style = MaterialTheme.typography.bodyMedium,
                    color = if (unsent) palette.metadata else MaterialTheme.colorScheme.onSurface,
                    textDecoration = if (unsent) TextDecoration.LineThrough else null,
                )
            }
        }
    }
}

@Composable
fun ChatScreen(vm: AppViewModel, state: AppUiState, settings: AppSettings, modifier: Modifier) {
    val chat = state.chat
    val palette = LocalBmllmPalette.current
    val busy = chat.generating || state.bench.running
    var input by rememberSaveable { mutableStateOf("") }
    var showNewDialog by rememberSaveable { mutableStateOf(false) }
    val listState = rememberLazyListState()
    val scope = rememberCoroutineScope()
    val streamingItem = chat.generating || chat.streamingText.isNotEmpty()
    val itemCount = chat.messages.size + if (streamingItem) 1 else 0
    var autoFollow by rememberSaveable { mutableStateOf(true) }
    val affinity = resolveAffinityPreset(settings.affinityPreset)

    val isAtBottom by remember {
        derivedStateOf {
            val info = listState.layoutInfo
            val total = info.totalItemsCount
            if (total == 0) {
                true
            } else {
                val last = info.visibleItemsInfo.lastOrNull()
                last != null && last.index == total - 1 &&
                    last.offset + last.size <= info.viewportEndOffset + 24
            }
        }
    }

    LaunchedEffect(listState.isScrollInProgress) {
        if (!listState.isScrollInProgress) {
            autoFollow = isAtBottom || itemCount == 0
        }
    }
    LaunchedEffect(itemCount, chat.streamingText.length, chat.streamingReasoning.length) {
        if (autoFollow && itemCount > 0) {
            listState.scrollToItem(itemCount - 1, 1_000_000)
        }
    }

    val backendLabel = when {
        chat.sessionReady && chat.activeBackend.isNotEmpty() -> chat.activeBackend
        chat.sessionRebuildNeeded -> "${chat.activeBackend.ifEmpty { settings.backend }} (rebuild)"
        else -> settings.backend
    }
    val workersLabel = if (chat.sessionReady) chat.activeWorkers.toString() else settings.workers.toString()
    val contextLimit = if (chat.contextLimit > 0) chat.contextLimit else settings.contextLen

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(horizontal = 12.dp, vertical = 8.dp),
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            ModelPicker(vm, state, enabled = !busy && !chat.loadingModel)
            Spacer(Modifier.weight(1f))
            ImportModelButton(vm, enabled = !busy && !chat.loadingModel)
        }
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState())
                .padding(top = 6.dp),
        ) {
            StatusBadge(
                state.engineStatus.modeLabel,
                if (state.engineStatus.nativeAvailable) palette.primary else palette.amber,
            )
            StatusBadge("BACKEND ${backendLabel.uppercase(Locale.US)}", palette.primary)
            StatusBadge("W=$workersLabel · ${affinity.label.uppercase(Locale.US)}", palette.gpu)
            chat.modelInfo?.let { info ->
                StatusBadge(info.quantization.uppercase(Locale.US), palette.metadata)
            }
        }
        if (!state.engineStatus.nativeAvailable) {
            InfoBanner(
                message = "Inspect-only mode: no native engine .so is packaged in this build. " +
                    "You can import and inspect GGUF headers and monitor live SoC telemetry; " +
                    "compile locally with Android NDK to enable libmunch_engine.so.",
                accentColor = palette.amber,
            )
        }
        if (chat.loadingModel) {
            LinearProgressIndicator(
                modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
                color = palette.primary,
                trackColor = palette.track,
            )
            Text(
                "Inspecting / loading GGUF model…",
                style = MaterialTheme.typography.bodySmall,
                color = palette.metadata,
            )
        }
        chat.modelInfo?.let { info ->
            Text(
                "${info.quantization} · ${info.nLayers}L · ${info.dim}d · max ctx ${info.maxSeqLen} · " +
                    "template ${info.chatTemplate} · weights ${fmtBytes(info.weightBytes)}",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.padding(top = 4.dp),
            )
        }
        Spacer(Modifier.height(4.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                "Context ${chat.contextUsed} / $contextLimit tokens",
                style = MaterialTheme.typography.labelMedium,
                color = if (chat.contextUsed >= contextLimit && contextLimit > 0) palette.amber else palette.metadata,
                modifier = Modifier.weight(1f),
            )
            Text(
                if (contextLimit > 0) "${(chat.contextUsed * 100 / contextLimit).coerceIn(0, 100)}%" else "N/A",
                style = MaterialTheme.typography.labelMedium,
                color = palette.metadata,
            )
        }
        ContextUsageBar(
            used = chat.contextUsed,
            limit = contextLimit,
            modifier = Modifier.padding(top = 3.dp),
        )
        Text(
            "Prefill ${if (chat.prefillTokS > 0.0) fmtSpeed(chat.prefillTokS) else "N/A"} tok/s · " +
                "Decode ${if (chat.decodeTokS > 0.0) fmtSpeed(chat.decodeTokS) else "N/A"} tok/s · " +
                "TTFT ${if (chat.ttftMs > 0.0) fmtSpeed(chat.ttftMs) else "N/A"} ms · gen ${chat.generated}",
            style = MaterialTheme.typography.labelSmall,
            color = palette.metadata,
            modifier = Modifier.padding(top = 4.dp),
        )
        Text(
            "ITL p50 ${fmtOpt(chat.itlP50Ms)} ms · p95 ${fmtOpt(chat.itlP95Ms)} ms · " +
                "KV ${fmtBytes(chat.kvCacheBytes)} · scratch ${fmtBytes(chat.scratchBytes)}",
            style = MaterialTheme.typography.labelSmall,
            color = palette.metadata,
        )
        if (chat.sessionRebuildNeeded) {
            WarningBanner(
                "Session rebuild needed: context, workers or backend changed. Next prompt rebuilds KV cache; messages stay.",
                actionLabel = "Rebuild now",
                onAction = vm::rebuildSessionNow,
            )
        }
        if (chat.cancelled || chat.cancelOutcome != null) {
            val message = when (chat.cancelOutcome) {
                "committed_partial" ->
                    "[cancelled — kept partial reply, ${chat.cancelAssistantTokens} tokens committed]"
                "rolled_back" -> "[cancelled during prompt — not sent]"
                else -> "Generation stopped by user (cancelled)."
            }
            Text(
                message,
                style = MaterialTheme.typography.bodySmall,
                color = palette.amber,
                modifier = Modifier.padding(top = 2.dp),
            )
        }
        if (chat.historyReset) {
            WarningBanner(
                "Conversation reset: this model cannot undo a stopped turn, so earlier messages are no longer in its memory.",
            )
        }
        if (chat.contextExhausted) {
            WarningBanner(
                "Context full: start a new conversation or raise the context length in Settings before continuing.",
            )
        }
        chat.error?.let { error ->
            ErrorBanner(error, onDismiss = vm::dismissChatError)
        }

        Box(modifier = Modifier.weight(1f).fillMaxWidth().padding(vertical = 6.dp)) {
            if (chat.messages.isEmpty() && !streamingItem && !chat.loadingModel) {
                Surface(
                    color = palette.card,
                    shape = RoundedCornerShape(10.dp),
                    border = BorderStroke(1.dp, palette.border),
                    modifier = Modifier.align(Alignment.Center).padding(8.dp),
                ) {
                    Column(
                        modifier = Modifier.padding(20.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        if (chat.models.isEmpty()) {
                            Text("No GGUF model imported", style = MaterialTheme.typography.titleMedium)
                            Text(
                                "Pick a local GGUF file with the Android file picker. Zero storage or INTERNET permissions are declared.",
                                style = MaterialTheme.typography.bodySmall,
                                color = palette.metadata,
                            )
                            ImportModelButton(vm, enabled = !busy)
                        } else if (chat.modelInfo == null) {
                            Text(
                                "No model loaded.",
                                style = MaterialTheme.typography.bodyMedium,
                                color = palette.metadata,
                            )
                        } else {
                            Text(
                                "Model ready · ${chat.modelInfo.quantization.uppercase(Locale.US)}",
                                style = MaterialTheme.typography.titleMedium,
                                color = palette.primary,
                            )
                            Text(
                                if (state.engineStatus.nativeAvailable) {
                                    "Type a prompt below. Inference runs on background threads with ${affinity.label} affinity (0x${affinity.coreMask.toString(16).uppercase(Locale.US)})."
                                } else {
                                    "GGUF header parsed cleanly. Real token generation requires packaging libmunch_engine.so or libbmllm_android.so."
                                },
                                style = MaterialTheme.typography.bodySmall,
                                color = palette.metadata,
                            )
                        }
                    }
                }
            } else {
                LazyColumn(
                    state = listState,
                    modifier = Modifier
                        .fillMaxSize()
                        .testTag("chat_message_list")
                        .semantics { contentDescription = "Conversation, ${chat.messages.size} messages" },
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    items(chat.messages) { message -> MessageBubble(message) }
                    if (streamingItem) {
                        item(key = "streaming") {
                            MessageBubble(
                                ChatMessage(
                                    "assistant",
                                    chat.streamingText,
                                    reasoning = chat.streamingReasoning.ifEmpty { null },
                                ),
                                streaming = true,
                            )
                        }
                    }
                }
            }
            if (!autoFollow && itemCount > 0) {
                OutlinedButton(
                    onClick = {
                        scope.launch {
                            listState.scrollToItem(itemCount - 1, 1_000_000)
                            autoFollow = true
                        }
                    },
                    shape = RoundedCornerShape(6.dp),
                    modifier = Modifier
                        .align(Alignment.BottomEnd)
                        .heightIn(min = 48.dp)
                        .padding(4.dp)
                        .testTag("jump_to_latest_button")
                        .semantics { contentDescription = "Jump to latest message" },
                ) { Text("Jump to latest", style = MaterialTheme.typography.labelSmall) }
            }
        }

        Row(verticalAlignment = Alignment.Bottom) {
            OutlinedTextField(
                value = input,
                onValueChange = { input = it },
                modifier = Modifier
                    .weight(1f)
                    .testTag("prompt_input")
                    .semantics { contentDescription = "Message input" },
                enabled = !chat.loadingModel,
                placeholder = { Text("Message…") },
                textStyle = MaterialTheme.typography.bodyMedium,
                maxLines = 5,
                shape = RoundedCornerShape(8.dp),
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                keyboardActions = KeyboardActions(
                    onSend = {
                        if (input.isNotBlank() && !chat.generating && chat.selectedModel != null &&
                            !state.bench.running
                        ) {
                            val text = input
                            input = ""
                            vm.sendPrompt(text)
                        }
                    },
                ),
            )
            Spacer(Modifier.width(8.dp))
            if (chat.generating) {
                Button(
                    onClick = vm::stopGeneration,
                    shape = RoundedCornerShape(8.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = palette.error),
                    modifier = Modifier
                        .heightIn(min = 52.dp)
                        .widthIn(min = 76.dp)
                        .testTag("stop_button")
                        .semantics { contentDescription = "Stop generating" },
                ) { Text("Stop") }
            } else {
                Button(
                    onClick = {
                        if (input.isNotBlank()) {
                            val text = input
                            input = ""
                            vm.sendPrompt(text)
                        }
                    },
                    enabled = input.isNotBlank() && chat.selectedModel != null &&
                        !chat.loadingModel && !state.bench.running,
                    shape = RoundedCornerShape(8.dp),
                    modifier = Modifier
                        .heightIn(min = 52.dp)
                        .widthIn(min = 76.dp)
                        .testTag("send_button")
                        .semantics { contentDescription = "Send message" },
                ) { Text("Send") }
            }
        }
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
        ) {
            Text(
                "temp ${String.format(Locale.US, "%.2f", settings.temperature)} · k=${settings.topK} · " +
                    "p=${String.format(Locale.US, "%.2f", settings.topP)} · max ${settings.maxNewTokens}",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                modifier = Modifier.weight(1f),
                maxLines = 2,
            )
            OutlinedButton(
                onClick = { showNewDialog = true },
                enabled = !chat.generating && !state.bench.running,
                shape = RoundedCornerShape(6.dp),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .testTag("new_chat_button")
                    .semantics { contentDescription = "New conversation" },
            ) { Text("New chat", style = MaterialTheme.typography.labelMedium) }
        }
    }

    if (showNewDialog) {
        AlertDialog(
            onDismissRequest = { showNewDialog = false },
            title = { Text("New conversation?", style = MaterialTheme.typography.titleLarge) },
            text = {
                Text(
                    "This clears all messages and resets the KV cache. The input history cannot be restored.",
                    style = MaterialTheme.typography.bodyMedium,
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        showNewDialog = false
                        vm.resetChat()
                    },
                    modifier = Modifier
                        .heightIn(min = 48.dp)
                        .testTag("confirm_new_chat_button")
                        .semantics { contentDescription = "Confirm new conversation" },
                ) { Text("Start new") }
            },
            dismissButton = {
                TextButton(
                    onClick = { showNewDialog = false },
                    modifier = Modifier.heightIn(min = 48.dp),
                ) { Text("Cancel") }
            },
        )
    }
}
