package org.baremetal.llm.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.baremetal.llm.R

/**
 * AMOLED dark industrial instrument-cluster palette tailored for the
 * POCO F4 (munch, Snapdragon 870 / SM8250-AC) E4 AMOLED display.
 */
data class BmllmPalette(
    val background: Color,
    val surface: Color,
    val card: Color,
    val cardElevated: Color,
    val border: Color,
    val borderBright: Color,
    val primary: Color,
    val gpu: Color,
    val dim: Color,
    val amber: Color,
    val error: Color,
    val metadata: Color,
    val success: Color,
    val track: Color,
)

val DarkPalette = BmllmPalette(
    background = Color(0xFF000000),
    surface = Color(0xFF080B0E),
    card = Color(0xFF0D1217),
    cardElevated = Color(0xFF131A21),
    border = Color(0xFF1D2832),
    borderBright = Color(0xFF2B3B49),
    primary = Color(0xFF34E5B0),
    gpu = Color(0xFF38BDF8),
    dim = Color(0xFF2E5C50),
    amber = Color(0xFFF5A623),
    error = Color(0xFFEF5350),
    metadata = Color(0xFF8294A4),
    success = Color(0xFF34E5B0),
    track = Color(0xFF18222B),
)

val LightPalette = BmllmPalette(
    background = Color(0xFFF3F6F8),
    surface = Color(0xFFFFFFFF),
    card = Color(0xFFFFFFFF),
    cardElevated = Color(0xFFE9EFF4),
    border = Color(0xFFC9D4DE),
    borderBright = Color(0xFFA7B8C7),
    primary = Color(0xFF0F765E),
    gpu = Color(0xFF0284C7),
    dim = Color(0xFF4F7A70),
    amber = Color(0xFFB45309),
    error = Color(0xFFB91C1C),
    metadata = Color(0xFF526371),
    success = Color(0xFF0F765E),
    track = Color(0xFFDCE5ED),
)

val LocalBmllmPalette = staticCompositionLocalOf { DarkPalette }

val DisplayFontFamily = FontFamily(
    Font(R.font.space_grotesk, FontWeight.Normal),
    Font(R.font.space_grotesk, FontWeight.Medium),
    Font(R.font.space_grotesk, FontWeight.SemiBold),
    Font(R.font.space_grotesk, FontWeight.Bold),
)

val MonoFontFamily = FontFamily(
    Font(R.font.jetbrains_mono, FontWeight.Normal),
    Font(R.font.jetbrains_mono, FontWeight.Medium),
    Font(R.font.jetbrains_mono, FontWeight.SemiBold),
    Font(R.font.jetbrains_mono, FontWeight.Bold),
)

val BodyFontFamily = FontFamily(
    Font(R.font.inter, FontWeight.Normal),
    Font(R.font.inter, FontWeight.Medium),
    Font(R.font.inter, FontWeight.SemiBold),
    Font(R.font.inter, FontWeight.Bold),
)

private val BmllmTypography = Typography(
    headlineSmall = TextStyle(
        fontFamily = DisplayFontFamily,
        fontWeight = FontWeight.Bold,
        fontSize = 24.sp,
        lineHeight = 30.sp,
        letterSpacing = (-0.5).sp,
    ),
    titleLarge = TextStyle(
        fontFamily = DisplayFontFamily,
        fontWeight = FontWeight.Bold,
        fontSize = 20.sp,
        lineHeight = 26.sp,
        letterSpacing = (-0.3).sp,
    ),
    titleMedium = TextStyle(
        fontFamily = DisplayFontFamily,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp,
        letterSpacing = (-0.1).sp,
    ),
    titleSmall = TextStyle(
        fontFamily = MonoFontFamily,
        fontWeight = FontWeight.SemiBold,
        fontSize = 11.sp,
        lineHeight = 16.sp,
        letterSpacing = 1.2.sp,
    ),
    bodyLarge = TextStyle(
        fontFamily = BodyFontFamily,
        fontWeight = FontWeight.Normal,
        fontSize = 15.sp,
        lineHeight = 23.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = BodyFontFamily,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 21.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = BodyFontFamily,
        fontWeight = FontWeight.Normal,
        fontSize = 12.sp,
        lineHeight = 17.sp,
    ),
    labelLarge = TextStyle(
        fontFamily = MonoFontFamily,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 17.sp,
        fontFeatureSettings = "tnum",
    ),
    labelMedium = TextStyle(
        fontFamily = MonoFontFamily,
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        lineHeight = 15.sp,
        fontFeatureSettings = "tnum",
    ),
    labelSmall = TextStyle(
        fontFamily = MonoFontFamily,
        fontWeight = FontWeight.Medium,
        fontSize = 10.sp,
        lineHeight = 14.sp,
        letterSpacing = 0.6.sp,
        fontFeatureSettings = "tnum",
    ),
)

private val BmllmShapes = Shapes(
    extraSmall = RoundedCornerShape(4.dp),
    small = RoundedCornerShape(6.dp),
    medium = RoundedCornerShape(8.dp),
    large = RoundedCornerShape(10.dp),
    extraLarge = RoundedCornerShape(12.dp),
)

fun resolveDarkTheme(themeMode: String, systemDark: Boolean): Boolean = when (themeMode) {
    "dark" -> true
    "light" -> false
    else -> systemDark
}

private val DarkColors = darkColorScheme(
    primary = DarkPalette.primary,
    onPrimary = Color(0xFF00140E),
    primaryContainer = Color(0xFF092A21),
    onPrimaryContainer = Color(0xFF9DF7D9),
    secondary = DarkPalette.gpu,
    onSecondary = Color(0xFF00131C),
    secondaryContainer = Color(0xFF092332),
    onSecondaryContainer = Color(0xFFB5E6FD),
    tertiary = DarkPalette.amber,
    onTertiary = Color(0xFF1F1400),
    tertiaryContainer = Color(0xFF332308),
    onTertiaryContainer = Color(0xFFFFDFA0),
    background = DarkPalette.background,
    onBackground = Color(0xFFE6EDF3),
    surface = DarkPalette.surface,
    onSurface = Color(0xFFE6EDF3),
    surfaceVariant = DarkPalette.card,
    onSurfaceVariant = Color(0xFFB6C4D1),
    outline = DarkPalette.border,
    outlineVariant = Color(0xFF131B22),
    error = DarkPalette.error,
    onError = Color(0xFF220505),
    errorContainer = Color(0xFF2E1010),
    onErrorContainer = Color(0xFFFFCFCB),
    scrim = Color(0xCC000000),
)

private val LightColors = lightColorScheme(
    primary = LightPalette.primary,
    onPrimary = Color.White,
    primaryContainer = Color(0xFFC6F3E4),
    onPrimaryContainer = Color(0xFF043026),
    secondary = LightPalette.gpu,
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFD2ECFA),
    onSecondaryContainer = Color(0xFF032D44),
    tertiary = LightPalette.amber,
    onTertiary = Color.White,
    tertiaryContainer = Color(0xFFFDE6C2),
    onTertiaryContainer = Color(0xFF3B1B00),
    background = LightPalette.background,
    onBackground = Color(0xFF101820),
    surface = LightPalette.surface,
    onSurface = Color(0xFF101820),
    surfaceVariant = LightPalette.card,
    onSurfaceVariant = Color(0xFF425260),
    outline = LightPalette.border,
    outlineVariant = Color(0xFFDCE5ED),
    error = LightPalette.error,
    onError = Color.White,
    errorContainer = Color(0xFFFEE2E2),
    onErrorContainer = Color(0xFF450A0A),
    scrim = Color(0x66000000),
)

@Composable
fun BmllmTheme(themeMode: String, content: @Composable () -> Unit) {
    val dark = resolveDarkTheme(themeMode, isSystemInDarkTheme())
    val palette = if (dark) DarkPalette else LightPalette
    CompositionLocalProvider(LocalBmllmPalette provides palette) {
        MaterialTheme(
            colorScheme = if (dark) DarkColors else LightColors,
            typography = BmllmTypography,
            shapes = BmllmShapes,
            content = content,
        )
    }
}
