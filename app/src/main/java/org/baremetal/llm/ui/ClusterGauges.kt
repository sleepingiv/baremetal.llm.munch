package org.baremetal.llm.ui

import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import kotlin.math.cos
import kotlin.math.sin

/**
 * Radial industrial arc gauge for SM8250-AC CPU cluster clock monitoring.
 * Shows honest N/A when frequency is unavailable or synthetic (emulator).
 */
@Composable
fun ClusterArcGauge(
    title: String,
    subtitle: String,
    curKhz: Long?,
    maxKhz: Long,
    accentColor: Color,
    isUnavailable: Boolean,
    onlineCount: Int,
    totalCount: Int,
    modifier: Modifier = Modifier,
) {
    val palette = LocalBmllmPalette.current
    val validKhz = if (!isUnavailable && curKhz != null && curKhz >= 100_000L) curKhz else null
    val targetFraction = if (validKhz != null && maxKhz > 0L) {
        (validKhz.toFloat() / maxKhz.toFloat()).coerceIn(0f, 1f)
    } else {
        0f
    }
    val animatedFraction by animateFloatAsState(
        targetValue = targetFraction,
        animationSpec = spring(stiffness = Spring.StiffnessLow, dampingRatio = 0.85f),
        label = "cluster_gauge_$title",
    )
    val ghzText = validKhz?.let { String.format(Locale.US, "%.2f", it / 1_000_000.0) } ?: "N/A"
    val maxGhzText = String.format(Locale.US, "%.2fG", maxKhz / 1_000_000.0)
    val a11yText = if (validKhz != null) {
        "$title cluster, $onlineCount of $totalCount online, $ghzText gigahertz of $maxGhzText"
    } else {
        "$title cluster, $onlineCount of $totalCount online, clock unavailable"
    }

    Surface(
        color = palette.card,
        shape = RoundedCornerShape(10.dp),
        border = BorderStroke(1.dp, if (validKhz != null) accentColor.copy(alpha = 0.28f) else palette.border),
        modifier = modifier.clearAndSetSemantics { contentDescription = a11yText },
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 10.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Text(
                text = title.uppercase(Locale.US),
                style = MaterialTheme.typography.labelSmall,
                color = accentColor,
                fontWeight = FontWeight.Bold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Spacer(Modifier.height(4.dp))
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .aspectRatio(1.18f),
                contentAlignment = Alignment.Center,
            ) {
                Canvas(modifier = Modifier.fillMaxSize().padding(4.dp)) {
                    val strokePx = 7.dp.toPx()
                    val diameter = minOf(size.width, size.height) - strokePx
                    val topLeft = Offset(
                        (size.width - diameter) / 2f,
                        (size.height - diameter) / 2f + strokePx * 0.25f,
                    )
                    val arcSize = Size(diameter, diameter)
                    val startAngle = 140f
                    val sweepTotal = 260f

                    // Background track
                    drawArc(
                        color = palette.track,
                        startAngle = startAngle,
                        sweepAngle = sweepTotal,
                        useCenter = false,
                        topLeft = topLeft,
                        size = arcSize,
                        style = Stroke(width = strokePx, cap = StrokeCap.Round),
                    )
                    // Subtle industrial ticks along outer arc
                    val center = Offset(topLeft.x + diameter / 2f, topLeft.y + diameter / 2f)
                    val tickOuter = diameter / 2f + strokePx * 0.85f
                    val tickInner = diameter / 2f + strokePx * 0.48f
                    for (i in 0..8) {
                        val deg = Math.toRadians((startAngle + (sweepTotal * i / 8f)).toDouble())
                        val sx = center.x + (cos(deg) * tickInner).toFloat()
                        val sy = center.y + (sin(deg) * tickInner).toFloat()
                        val ex = center.x + (cos(deg) * tickOuter).toFloat()
                        val ey = center.y + (sin(deg) * tickOuter).toFloat()
                        val activeTick = (i / 8f) <= animatedFraction && validKhz != null
                        drawLine(
                            color = if (activeTick) accentColor.copy(alpha = 0.8f) else palette.borderBright,
                            start = Offset(sx, sy),
                            end = Offset(ex, ey),
                            strokeWidth = if (i % 4 == 0) 1.6.dp.toPx() else 1.dp.toPx(),
                        )
                    }
                    // Active sweep arc
                    if (animatedFraction > 0.001f) {
                        drawArc(
                            color = accentColor,
                            startAngle = startAngle,
                            sweepAngle = sweepTotal * animatedFraction,
                            useCenter = false,
                            topLeft = topLeft,
                            size = arcSize,
                            style = Stroke(width = strokePx, cap = StrokeCap.Round),
                        )
                    }
                }
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    modifier = Modifier.padding(top = 6.dp),
                ) {
                    Text(
                        text = ghzText,
                        style = MaterialTheme.typography.titleMedium.copy(
                            fontFamily = MonoFontFamily,
                            fontSize = if (validKhz != null) 16.sp else 14.sp,
                            fontFeatureSettings = "tnum",
                        ),
                        fontWeight = FontWeight.Bold,
                        color = if (validKhz != null) MaterialTheme.colorScheme.onSurface else palette.metadata,
                        maxLines = 1,
                    )
                    Text(
                        text = if (validKhz != null) "GHz / $maxGhzText" else "max $maxGhzText",
                        style = MaterialTheme.typography.labelSmall.copy(fontSize = 8.5.sp),
                        color = palette.metadata,
                        maxLines = 1,
                    )
                }
            }
            Text(
                text = subtitle,
                style = MaterialTheme.typography.labelSmall.copy(fontSize = 9.sp),
                color = palette.metadata,
                textAlign = TextAlign.Center,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            Spacer(Modifier.height(3.dp))
            Row(
                horizontalArrangement = Arrangement.spacedBy(3.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                repeat(totalCount.coerceAtMost(4)) { idx ->
                    Box(
                        modifier = Modifier
                            .size(5.dp)
                            .background(
                                color = if (idx < onlineCount) accentColor else palette.track,
                                shape = CircleShape,
                            ),
                    )
                }
            }
        }
    }
}

/**
 * Compact horizontal compute-unit availability strip for CPU / GPU / DSP.
 */
@Composable
fun ComputeUnitRow(
    unitLabel: String,
    hardwareName: String,
    statusLabel: String,
    statusColor: Color,
    detail: String,
    modifier: Modifier = Modifier,
) {
    val palette = LocalBmllmPalette.current
    Surface(
        color = palette.cardElevated,
        shape = RoundedCornerShape(6.dp),
        border = BorderStroke(1.dp, palette.border),
        modifier = modifier
            .fillMaxWidth()
            .semantics(mergeDescendants = true) {
                contentDescription = "$unitLabel, $hardwareName, $statusLabel. $detail"
            },
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 10.dp, vertical = 9.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Box(
                modifier = Modifier
                    .size(8.dp)
                    .background(statusColor, shape = CircleShape),
            )
            Column(modifier = Modifier.weight(1f)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(
                        unitLabel,
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.onSurface,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        hardwareName,
                        style = MaterialTheme.typography.labelSmall,
                        color = palette.metadata,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Spacer(Modifier.height(2.dp))
                Text(
                    detail,
                    style = MaterialTheme.typography.bodySmall,
                    color = palette.metadata,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            StatusBadge(text = statusLabel, color = statusColor)
        }
    }
}

/**
 * Compact segmented thermal gauge bar paired with PowerManager status and battery temp.
 */
@Composable
fun ThermalGaugeBar(
    thermalStatus: Int?,
    batteryTempMc: Int?,
    modifier: Modifier = Modifier,
) {
    val palette = LocalBmllmPalette.current
    val segments = 6
    val activeLevel = (thermalStatus ?: -1).coerceIn(0, segments)
    val levelColor = when (thermalStatus) {
        0 -> palette.primary
        1 -> palette.primary
        2 -> palette.amber
        3, 4, 5, 6 -> palette.error
        else -> palette.metadata
    }
    val statusName = when (thermalStatus) {
        0 -> "NONE"
        1 -> "LIGHT"
        2 -> "MODERATE"
        3 -> "SEVERE"
        4 -> "CRITICAL"
        5 -> "EMERGENCY"
        6 -> "SHUTDOWN"
        else -> "N/A"
    }
    val tempText = if (batteryTempMc != null) {
        String.format(Locale.US, "%.1f °C", batteryTempMc / 1000.0)
    } else {
        "N/A"
    }
    Column(
        modifier = modifier
            .fillMaxWidth()
            .clearAndSetSemantics {
                contentDescription = "Thermal status $statusName, battery temperature $tempText"
            },
        verticalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                "THERMAL $statusName",
                style = MaterialTheme.typography.labelMedium,
                color = levelColor,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier.weight(1f),
            )
            Text(
                "BAT $tempText",
                style = MaterialTheme.typography.labelLarge,
                color = if (batteryTempMc != null) MaterialTheme.colorScheme.onSurface else palette.metadata,
            )
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            repeat(segments) { idx ->
                val filled = thermalStatus != null && idx < activeLevel.coerceAtLeast(if (thermalStatus == 0) 1 else 0)
                val segColor = when {
                    !filled -> palette.track
                    idx >= 3 -> palette.error
                    idx == 2 -> palette.amber
                    else -> palette.primary
                }
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(7.dp)
                        .background(segColor, RoundedCornerShape(2.dp)),
                )
            }
        }
    }
}
