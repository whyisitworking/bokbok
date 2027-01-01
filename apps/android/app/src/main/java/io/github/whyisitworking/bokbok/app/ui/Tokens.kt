package io.github.whyisitworking.bokbok.app.ui

import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp

object Space { val xs = 4.dp; val s = 8.dp; val m = 12.dp; val l = 16.dp; val xl = 24.dp; val xxl = 48.dp }

object Size {
    val icon = 24.dp; val smallIcon = 20.dp; val target = 48.dp
    val button = 56.dp; val smallButton = 40.dp
    val playWidth = 72.dp; val playHeight = 56.dp
    val row = 56.dp; val tallRow = 72.dp; val topBar = 64.dp
    val barBlock = 64.dp      // the bar, with the times below
    val bar = 4.dp; val thumbWidth = 4.dp; val thumbHeight = 20.dp
    val content = 640.dp      // the widest the content gets
    val textArea = 152.dp; val line = 1.dp
    val narrow = 390.dp       // a screen narrower than this has less room between things
}

object Corner { val small = 4.dp; val notice = 12.dp; val sheet = 28.dp }

/** How far an icon button moves out, so that the icon itself stands on the edge: (48 - 24) / 2. */
val iconInset = 12.dp
const val DIMMED = 0.38f

/** From this font scale on, buttons give their words more of the width. */
const val LARGE_LETTERS = 1.3f

internal val LightColors = lightColorScheme(
    surface = Color(0xFFFAFAFD),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainer = Color(0xFFECEDF5),
    onSurface = Color(0xFF191A24),
    onSurfaceVariant = Color(0xFF50525F),
    primary = Color(0xFF2F3BE0),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFE0E2FF),
    onPrimaryContainer = Color(0xFF1B2494),
    outline = Color(0xFF767887),
    outlineVariant = Color(0xFFD5D6E0),
    background = Color(0xFFFAFAFD),
    onBackground = Color(0xFF191A24),
    surfaceContainerLow = Color(0xFFFFFFFF),
    surfaceContainerHigh = Color(0xFFECEDF5),
    surfaceContainerHighest = Color(0xFFECEDF5),
    surfaceVariant = Color(0xFFECEDF5),
    secondary = Color(0xFF2F3BE0),
    tertiary = Color(0xFF2F3BE0),
    surfaceTint = Color(0xFF2F3BE0),
    onSecondary = Color(0xFFFFFFFF),
    onTertiary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFE0E2FF),
    tertiaryContainer = Color(0xFFE0E2FF),
    onSecondaryContainer = Color(0xFF1B2494),
    onTertiaryContainer = Color(0xFF1B2494),
    error = Color(0xFF191A24),
    scrim = Color.Black,
)

internal val DarkColors = darkColorScheme(
    surface = Color(0xFF111218),
    surfaceContainerLowest = Color(0xFF1C1D25),
    surfaceContainer = Color(0xFF272933),
    onSurface = Color(0xFFE6E7EF),
    onSurfaceVariant = Color(0xFFB4B6C4),
    primary = Color(0xFFF4DB6A),
    onPrimary = Color(0xFF2A2400),
    primaryContainer = Color(0xFF454020),
    onPrimaryContainer = Color(0xFFFBE992),
    outline = Color(0xFF8E90A0),
    outlineVariant = Color(0xFF3A3C49),
    background = Color(0xFF111218),
    onBackground = Color(0xFFE6E7EF),
    surfaceContainerLow = Color(0xFF1C1D25),
    surfaceContainerHigh = Color(0xFF272933),
    surfaceContainerHighest = Color(0xFF272933),
    surfaceVariant = Color(0xFF272933),
    secondary = Color(0xFFF4DB6A),
    tertiary = Color(0xFFF4DB6A),
    surfaceTint = Color(0xFFF4DB6A),
    onSecondary = Color(0xFF2A2400),
    onTertiary = Color(0xFF2A2400),
    secondaryContainer = Color(0xFF454020),
    tertiaryContainer = Color(0xFF454020),
    onSecondaryContainer = Color(0xFFFBE992),
    onTertiaryContainer = Color(0xFFFBE992),
    error = Color(0xFFE6E7EF),
    scrim = Color.Black,
)
