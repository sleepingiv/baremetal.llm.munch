package org.baremetal.llm.ui

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import org.baremetal.llm.AppViewModel
import org.baremetal.llm.data.SM8250_AFFINITY_PRESETS
import org.baremetal.llm.model.ModelLoadProgress
import java.util.Locale

fun fmtBytes(bytes: Long): String = when {
    bytes >= 1_000_000_000L -> String.format(Locale.US, "%.2f GB", bytes / 1e9)
    bytes >= 1_000_000L -> String.format(Locale.US, "%.1f MB", bytes / 1e6)
    bytes >= 1000L -> String.format(Locale.US, "%.1f kB", bytes / 1e3)
    else -> "$bytes B"
}

fun fmtSpeed(v: Double): String = if (!v.isFinite()) "N/A" else String.format(Locale.US, "%.2f", v)

fun queryDisplayName(context: Context, uri: Uri): String? = try {
    context.contentResolver.query(
        uri,
        arrayOf(OpenableColumns.DISPLAY_NAME),
        null,
        null,
        null,
    )?.use { cursor ->
        if (cursor.moveToFirst()) {
            val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (idx >= 0) cursor.getString(idx) else null
        } else {
            null
        }
    }
} catch (_: Throwable) {
    null
}

@Composable
fun ImportModelButton(
    vm: AppViewModel,
    enabled: Boolean = true,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val palette = LocalBmllmPalette.current
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            vm.importModel(uri, queryDisplayName(context, uri))
        }
    }
    OutlinedButton(
        onClick = { launcher.launch(arrayOf("*/*")) },
        enabled = enabled,
        shape = RoundedCornerShape(6.dp),
        border = BorderStroke(1.dp, if (enabled) palette.primary.copy(alpha = 0.55f) else palette.border),
        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
        modifier = modifier
            .heightIn(min = 48.dp)
            .testTag("import_model_button")
            .semantics { contentDescription = "Import GGUF model file" },
    ) {
        Text("Import model", style = MaterialTheme.typography.labelLarge)
    }
}

@Composable
fun AffinityPresetSelector(
    selectedId: String,
    onSelect: (String) -> Unit,
    enabled: Boolean = true,
    modifier: Modifier = Modifier,
) {
    val palette = LocalBmllmPalette.current
    val selected = SM8250_AFFINITY_PRESETS.firstOrNull { it.id == selectedId }
        ?: SM8250_AFFINITY_PRESETS.first()
    Column(modifier = modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            SM8250_AFFINITY_PRESETS.forEach { preset ->
                val isSelected = preset.id == selected.id
                FilterChip(
                    selected = isSelected,
                    enabled = enabled,
                    onClick = { onSelect(preset.id) },
                    label = {
                        Text(
                            "${preset.label} (${preset.coresLabel})",
                            style = MaterialTheme.typography.labelMedium,
                            maxLines = 1,
                        )
                    },
                    shape = RoundedCornerShape(6.dp),
                    modifier = Modifier
                        .heightIn(min = 48.dp)
                        .testTag("affinity_chip_${preset.id}")
                        .semantics {
                            contentDescription = "${preset.label}, cores ${preset.coresLabel}, mask 0x${
                                preset.coreMask.toString(16).uppercase(Locale.US)
                            }" + if (isSelected) ", selected" else ""
                        },
                    colors = FilterChipDefaults.filterChipColors(
                        selectedContainerColor = palette.primary.copy(alpha = 0.14f),
                        selectedLabelColor = palette.primary,
                        labelColor = palette.metadata,
                    ),
                    border = FilterChipDefaults.filterChipBorder(
                        enabled = enabled,
                        selected = isSelected,
                        borderColor = palette.border,
                        selectedBorderColor = palette.primary.copy(alpha = 0.6f),
                    ),
                )
            }
        }
        Text(
            "Mask 0x${selected.coreMask.toString(16).uppercase(Locale.US)} · ${selected.description}",
            style = MaterialTheme.typography.labelSmall,
            color = palette.metadata,
        )
    }
}

@Composable
fun StepperRow(
    label: String,
    value: String,
    onMinus: () -> Unit,
    onPlus: () -> Unit,
    enabled: Boolean = true,
    minusEnabled: Boolean = enabled,
    plusEnabled: Boolean = enabled,
    hint: String? = null,
    tagPrefix: String? = null,
) {
    val palette = LocalBmllmPalette.current
    val resolvedTag = tagPrefix ?: label.lowercase(Locale.US).replace(Regex("[^a-z0-9]+"), "_").trim('_')
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 3.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 6.dp)) {
            Text(
                label,
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurface,
            )
            if (hint != null) {
                Text(
                    hint,
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.metadata,
                )
            }
        }
        OutlinedButton(
            onClick = onMinus,
            enabled = minusEnabled,
            shape = RoundedCornerShape(6.dp),
            border = BorderStroke(1.dp, if (minusEnabled) palette.borderBright else palette.border),
            contentPadding = PaddingValues(0.dp),
            modifier = Modifier
                .size(48.dp)
                .testTag("${resolvedTag}_minus")
                .semantics { contentDescription = "Decrease $label" },
        ) { Text("−", style = MaterialTheme.typography.titleMedium) }
        Text(
            value,
            modifier = Modifier
                .widthIn(min = 64.dp)
                .padding(horizontal = 6.dp),
            style = MaterialTheme.typography.labelLarge,
            color = MaterialTheme.colorScheme.onSurface,
            textAlign = TextAlign.Center,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        OutlinedButton(
            onClick = onPlus,
            enabled = plusEnabled,
            shape = RoundedCornerShape(6.dp),
            border = BorderStroke(1.dp, if (plusEnabled) palette.borderBright else palette.border),
            contentPadding = PaddingValues(0.dp),
            modifier = Modifier
                .size(48.dp)
                .testTag("${resolvedTag}_plus")
                .semantics { contentDescription = "Increase $label" },
        ) { Text("+", style = MaterialTheme.typography.titleMedium) }
    }
}

@Composable
fun SectionCard(
    title: String,
    modifier: Modifier = Modifier,
    accentColor: Color? = null,
    content: @Composable () -> Unit,
) {
    val palette = LocalBmllmPalette.current
    val resolvedAccent = accentColor ?: palette.primary
    Surface(
        color = palette.card,
        shape = RoundedCornerShape(8.dp),
        border = BorderStroke(1.dp, palette.border),
        modifier = modifier
            .fillMaxWidth()
            .padding(vertical = 4.dp),
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(width = 3.dp, height = 12.dp)
                        .background(resolvedAccent, RoundedCornerShape(1.dp)),
                )
                Text(
                    title.uppercase(Locale.US),
                    style = MaterialTheme.typography.titleSmall,
                    color = resolvedAccent,
                    fontWeight = FontWeight.SemiBold,
                )
            }
            Spacer(Modifier.height(8.dp))
            content()
        }
    }
}

@Composable
fun MetricRow(
    label: String,
    value: String,
    valueColor: Color? = null,
    hint: String? = null,
) {
    val palette = LocalBmllmPalette.current
    val resolvedColor = valueColor ?: if (value == "N/A") palette.metadata else MaterialTheme.colorScheme.onSurface
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 3.dp)
            .semantics(mergeDescendants = true) {
                contentDescription = "$label: $value" + (hint?.let { ", $it" } ?: "")
            },
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                label,
                modifier = Modifier.weight(1f).padding(end = 8.dp),
                style = MaterialTheme.typography.bodySmall,
                color = palette.metadata,
            )
            Text(
                value,
                style = MaterialTheme.typography.labelLarge,
                color = resolvedColor,
                textAlign = TextAlign.End,
            )
        }
        if (hint != null) {
            Text(
                hint,
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata.copy(alpha = 0.85f),
            )
        }
    }
}

@Composable
fun StatusBadge(
    text: String,
    color: Color,
    modifier: Modifier = Modifier,
) {
    Surface(
        color = color.copy(alpha = 0.12f),
        border = BorderStroke(1.dp, color.copy(alpha = 0.45f)),
        shape = RoundedCornerShape(4.dp),
        modifier = modifier.semantics(mergeDescendants = true) {
            contentDescription = text
        },
    ) {
        Text(
            text,
            modifier = Modifier.padding(horizontal = 7.dp, vertical = 3.dp),
            style = MaterialTheme.typography.labelSmall,
            color = color,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

@Composable
fun ContextUsageBar(
    used: Int,
    limit: Int,
    modifier: Modifier = Modifier,
) {
    val palette = LocalBmllmPalette.current
    val fraction = if (limit > 0) (used.toFloat() / limit).coerceIn(0f, 1f) else 0f
    val color = when {
        fraction >= 0.9f -> palette.error
        fraction >= 0.75f -> palette.amber
        else -> palette.primary
    }
    val percent = (fraction * 100).toInt()
    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(7.dp)
            .background(palette.track, RoundedCornerShape(2.dp))
            .border(1.dp, palette.border, RoundedCornerShape(2.dp))
            .clearAndSetSemantics {
                contentDescription = "Context used $used of $limit tokens, $percent percent"
            },
    ) {
        if (fraction > 0f) {
            Box(
                modifier = Modifier
                    .fillMaxWidth(fraction)
                    .height(7.dp)
                    .background(color, RoundedCornerShape(2.dp)),
            )
        }
    }
}

@Composable
fun Sparkline(
    values: List<Double>,
    label: String,
    modifier: Modifier = Modifier,
) {
    val palette = LocalBmllmPalette.current
    if (values.isEmpty()) {
        Box(
            modifier = modifier
                .fillMaxWidth()
                .height(96.dp)
                .background(palette.cardElevated, RoundedCornerShape(6.dp))
                .border(1.dp, palette.border, RoundedCornerShape(6.dp))
                .clearAndSetSemantics {
                    contentDescription = "$label: N/A, no measured samples"
                },
            contentAlignment = Alignment.Center,
        ) {
            Text(
                "N/A — no measured samples yet",
                style = MaterialTheme.typography.bodySmall,
                color = palette.metadata,
            )
        }
        return
    }
    val latest = values.last()
    val minValue = values.minOrNull() ?: latest
    val maxValue = values.maxOrNull() ?: latest
    val lo = if (maxValue > minValue) minValue else minValue * 0.9 - 1.0
    val hi = if (maxValue > minValue) maxValue else maxValue * 1.1 + 1.0
    val description = String.format(
        Locale.US,
        "%s sparkline, %d measured samples, latest %.2f, minimum %.2f, maximum %.2f",
        label,
        values.size,
        latest,
        minValue,
        maxValue,
    )
    Canvas(
        modifier = modifier
            .fillMaxWidth()
            .height(96.dp)
            .background(palette.cardElevated, RoundedCornerShape(6.dp))
            .border(1.dp, palette.border, RoundedCornerShape(6.dp))
            .padding(8.dp)
            .clearAndSetSemantics { contentDescription = description },
    ) {
        val stroke = 1.8.dp.toPx()
        // Subtle horizontal grid lines
        for (i in 1..3) {
            val y = size.height * i / 4f
            drawLine(
                color = palette.border,
                start = Offset(0f, y),
                end = Offset(size.width, y),
                strokeWidth = 1f,
            )
        }
        val span = (hi - lo).takeIf { it > 0.0 } ?: 1.0
        val step = if (values.size > 1) size.width / (values.size - 1) else 0f
        var previous: Offset? = null
        values.forEachIndexed { index, value ->
            val x = if (values.size > 1) index * step else size.width / 2f
            val normalized = ((value - lo) / span).coerceIn(0.0, 1.0)
            val y = (size.height * (1.0 - normalized)).toFloat()
            val point = Offset(x, y)
            if (previous != null) {
                drawLine(
                    color = palette.primary,
                    start = previous!!,
                    end = point,
                    strokeWidth = stroke,
                    cap = StrokeCap.Round,
                )
            }
            previous = point
        }
        val lastPoint = previous
        if (lastPoint != null) {
            drawCircle(color = palette.primary.copy(alpha = 0.25f), radius = stroke * 3.0f, center = lastPoint)
            drawCircle(color = palette.primary, radius = stroke * 1.5f, center = lastPoint)
        }
    }
}

@Composable
fun ErrorBanner(message: String, onDismiss: () -> Unit) {
    val palette = LocalBmllmPalette.current
    Surface(
        color = MaterialTheme.colorScheme.errorContainer,
        border = BorderStroke(1.dp, palette.error.copy(alpha = 0.6f)),
        shape = RoundedCornerShape(6.dp),
        modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                message,
                color = MaterialTheme.colorScheme.onErrorContainer,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.weight(1f).padding(10.dp),
            )
            TextButton(
                onClick = onDismiss,
                modifier = Modifier
                    .heightIn(min = 48.dp)
                    .testTag("dismiss_error_button")
                    .semantics { contentDescription = "Dismiss error" },
            ) { Text("Dismiss", color = palette.error) }
        }
    }
}

@Composable
fun WarningBanner(
    message: String,
    actionLabel: String? = null,
    onAction: (() -> Unit)? = null,
) {
    val palette = LocalBmllmPalette.current
    Surface(
        color = palette.amber.copy(alpha = 0.09f),
        border = BorderStroke(1.dp, palette.amber.copy(alpha = 0.5f)),
        shape = RoundedCornerShape(6.dp),
        modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                message,
                color = palette.amber,
                style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.weight(1f),
            )
            if (actionLabel != null && onAction != null) {
                TextButton(
                    onClick = onAction,
                    modifier = Modifier
                        .heightIn(min = 48.dp)
                        .testTag("warning_action_button")
                        .semantics { contentDescription = actionLabel },
                ) { Text(actionLabel, color = palette.amber, style = MaterialTheme.typography.labelLarge) }
            }
        }
    }
}

@Composable
fun InfoBanner(message: String, accentColor: Color? = null) {
    val palette = LocalBmllmPalette.current
    val accent = accentColor ?: palette.gpu
    Surface(
        color = accent.copy(alpha = 0.08f),
        border = BorderStroke(1.dp, accent.copy(alpha = 0.4f)),
        shape = RoundedCornerShape(6.dp),
        modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
    ) {
        Text(
            message,
            modifier = Modifier.padding(10.dp),
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.bodySmall,
        )
    }
}

@Composable
fun ModelLoadProgressCard(
    modelName: String?,
    progress: ModelLoadProgress,
    modifier: Modifier = Modifier,
) {
    val palette = LocalBmllmPalette.current
    val accent = if (progress.isImporting) palette.gpu else palette.primary
    val stageTitle = progress.stage.ifBlank {
        if (progress.isImporting) "Importing model" else "Loading GGUF model"
    }
    val pct = progress.progress?.let { (it.coerceIn(0f, 1f) * 100f).toInt() }
    val statusText = pct?.let { "$it%" } ?: "ACTIVE"
    val a11yDesc = buildString {
        append(stageTitle)
        if (!modelName.isNullOrBlank()) append(" ").append(modelName)
        if (pct != null) append(", ").append(pct).append(" percent")
        if (progress.detail.isNotBlank()) append(", ").append(progress.detail)
    }

    Surface(
        color = palette.card,
        border = BorderStroke(1.dp, accent.copy(alpha = 0.45f)),
        shape = RoundedCornerShape(8.dp),
        modifier = modifier
            .fillMaxWidth()
            .padding(vertical = 4.dp)
            .testTag("model_load_progress_card")
            .semantics { contentDescription = a11yDesc },
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    stageTitle.uppercase(Locale.US),
                    style = MaterialTheme.typography.titleSmall,
                    color = accent,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                Text(
                    statusText,
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                    color = accent,
                    maxLines = 1,
                )
            }
            if (!modelName.isNullOrBlank()) {
                Text(
                    modelName,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            val barModifier = Modifier
                .fillMaxWidth()
                .height(6.dp)
                .testTag("model_load_progress_bar")
            val rawProgress = progress.progress
            if (rawProgress != null) {
                val animatedProgress by animateFloatAsState(
                    targetValue = rawProgress.coerceIn(0f, 1f),
                    animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
                    label = "model_load_progress",
                )
                LinearProgressIndicator(
                    progress = { animatedProgress },
                    modifier = barModifier,
                    color = accent,
                    trackColor = palette.track,
                    strokeCap = StrokeCap.Round,
                    gapSize = 0.dp,
                    drawStopIndicator = {},
                )
            } else {
                LinearProgressIndicator(
                    modifier = barModifier,
                    color = accent,
                    trackColor = palette.track,
                    strokeCap = StrokeCap.Round,
                )
            }
            if (progress.detail.isNotBlank()) {
                Text(
                    progress.detail,
                    style = MaterialTheme.typography.bodySmall,
                    color = palette.metadata,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

