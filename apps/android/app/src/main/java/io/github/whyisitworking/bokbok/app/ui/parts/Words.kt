package io.github.whyisitworking.bokbok.app.ui.parts

import android.content.res.Resources
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.TransformOrigin
import androidx.compose.ui.layout.layout
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.constrainWidth
import io.github.whyisitworking.bokbok.app.R
import java.util.Locale
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.time.Duration
import kotlin.time.DurationUnit

fun clock(time: Duration): String {
    val all = time.inWholeSeconds
    val hours = all / 3600
    val minutes = all / 60 % 60
    val seconds = all % 60
    return if (hours > 0) String.format(Locale.US, "%d:%02d:%02d", hours, minutes, seconds)
    else String.format(Locale.US, "%d:%02d", minutes, seconds)
}

fun inWords(resources: Resources, time: Duration): String {
    val seconds = time.inWholeSeconds.toInt()
    if (seconds < 60) return resources.getQuantityString(R.plurals.seconds, seconds, seconds)
    val minutes = (seconds / 60.0).roundToInt()
    return resources.getQuantityString(R.plurals.minutes, minutes, minutes)
}

fun computing(time: Duration): String {
    val seconds = max(time.toDouble(DurationUnit.SECONDS), 0.1)
    // From 9.95 one decimal would round up to "10.0".
    return String.format(Locale.US, if (seconds < 9.95) "%.1f" else "%.0f", seconds)
}

fun speedText(speed: Float): String = String.format(Locale.US, "%.1f", speed)

/**
 * Words on one line, drawn smaller where they are wider than their place. Not Material's autoSize: on one
 * line it left words cut off.
 */
internal fun Modifier.shrunkToFit(): Modifier = layout { measurable, constraints ->
    val placeable = measurable.measure(constraints.copy(minWidth = 0, maxWidth = Constraints.Infinity))
    val width = constraints.constrainWidth(placeable.width)
    val scale = if (placeable.width > width) width.toFloat() / placeable.width else 1f
    layout(width, placeable.height) {
        placeable.placeWithLayer(0, 0) {
            scaleX = scale
            scaleY = scale
            transformOrigin = TransformOrigin(0f, 0.5f)
        }
    }
}
