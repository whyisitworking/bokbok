package io.github.whyisitworking.bokbok.app.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.runtime.Composable
import androidx.compose.ui.text.ExperimentalTextApi
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import io.github.whyisitworking.bokbok.app.R

@OptIn(ExperimentalTextApi::class) // variable font settings
private val rubik = FontFamily(
    listOf(FontWeight.Normal, FontWeight.Medium).map { weight ->
        Font(R.font.rubik, weight, variationSettings = FontVariation.Settings(FontVariation.weight(weight.weight)))
    },
)

private val typography = Typography().let { material ->
    Typography(
        displayLarge = material.displayLarge.copy(fontFamily = rubik),
        displayMedium = material.displayMedium.copy(fontFamily = rubik),
        displaySmall = material.displaySmall.copy(fontFamily = rubik),
        headlineLarge = material.headlineLarge.copy(fontFamily = rubik),
        titleSmall = material.titleSmall.copy(fontFamily = rubik),
        bodySmall = material.bodySmall.copy(fontFamily = rubik),
        labelSmall = material.labelSmall.copy(fontFamily = rubik),
        headlineMedium = material.headlineMedium.copy(
            fontFamily = rubik, fontSize = 28.sp, lineHeight = 36.sp, fontWeight = FontWeight.Normal, letterSpacing = 0.sp,
        ),
        headlineSmall = material.headlineSmall.copy(
            fontFamily = rubik, fontSize = 24.sp, lineHeight = 32.sp, fontWeight = FontWeight.Normal, letterSpacing = 0.sp,
        ),
        titleLarge = material.titleLarge.copy(
            fontFamily = rubik, fontSize = 22.sp, lineHeight = 28.sp, fontWeight = FontWeight.Normal, letterSpacing = 0.sp,
        ),
        titleMedium = material.titleMedium.copy(
            fontFamily = rubik, fontSize = 16.sp, lineHeight = 24.sp, fontWeight = FontWeight.Medium, letterSpacing = 0.15.sp,
        ),
        bodyLarge = material.bodyLarge.copy(
            fontFamily = rubik, fontSize = 16.sp, lineHeight = 24.sp, fontWeight = FontWeight.Normal, letterSpacing = 0.5.sp,
        ),
        bodyMedium = material.bodyMedium.copy(
            fontFamily = rubik, fontSize = 14.sp, lineHeight = 20.sp, fontWeight = FontWeight.Normal, letterSpacing = 0.25.sp,
        ),
        labelLarge = material.labelLarge.copy(
            fontFamily = rubik, fontSize = 14.sp, lineHeight = 20.sp, fontWeight = FontWeight.Medium, letterSpacing = 0.1.sp,
        ),
        labelMedium = material.labelMedium.copy(
            fontFamily = rubik, fontSize = 12.sp, lineHeight = 16.sp, fontWeight = FontWeight.Medium, letterSpacing = 0.5.sp,
        ),
    )
}

/** The app's own colours, never the ones from the wallpaper. */
@Composable
fun BokbokTheme(content: @Composable () -> Unit) {
    val colors = if (isSystemInDarkTheme()) DarkColors else LightColors
    MaterialTheme(colorScheme = colors, typography = typography, content = content)
}
