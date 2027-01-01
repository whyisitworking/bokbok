package io.github.whyisitworking.bokbok.app.ui.parts

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.progressSemantics
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size as Area
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.disabled
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.setProgress
import androidx.compose.ui.semantics.stateDescription
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.ui.DIMMED
import io.github.whyisitworking.bokbok.app.ui.Size

@Composable
fun ProgressLine(fraction: Float, modifier: Modifier = Modifier) {
    val track = MaterialTheme.colorScheme.outlineVariant
    val done = MaterialTheme.colorScheme.primary
    val part = fraction.coerceIn(0f, 1f)
    Canvas(modifier.fillMaxWidth().height(Size.bar).progressSemantics(part)) { bar(part, track, done) }
}

/** The bar of the player: 4 high, thumb 4 x 20, in 48. Speaks [spoken]; screen readers change it by [onStep] with -1 or 1. */
@Composable
fun PlaceBar(
    fraction: Float,
    spoken: String,
    enabled: Boolean,
    onJump: (Float) -> Unit,
    onStep: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val track = MaterialTheme.colorScheme.outlineVariant
    val done = MaterialTheme.colorScheme.primary
    val name = stringResource(R.string.place_in_text)
    val jump by rememberUpdatedState(onJump)
    // While a finger drags, the thumb follows it and the jump waits until it lifts.
    var dragged by remember { mutableStateOf<Float?>(null) }
    val part = fraction.coerceIn(0f, 1f)
    Canvas(
        modifier
            .fillMaxWidth()
            .height(Size.target)
            .alpha(if (enabled) 1f else DIMMED)
            .semantics {
                contentDescription = name
                stateDescription = spoken
                progressBarRangeInfo = ProgressBarRangeInfo(part, 0f..1f)
                if (enabled) {
                    setProgress { target ->
                        if (target == part) return@setProgress false
                        onStep(if (target > part) 1 else -1)
                        true
                    }
                } else {
                    disabled()
                }
            }
            .pointerInput(enabled) {
                if (enabled) detectTapGestures { jump((it.x / size.width).coerceIn(0f, 1f)) }
            }
            .pointerInput(enabled) {
                if (enabled) {
                    detectHorizontalDragGestures(
                        onDragStart = { dragged = (it.x / size.width).coerceIn(0f, 1f) },
                        onDragEnd = {
                            dragged?.let(jump)
                            dragged = null
                        },
                        onDragCancel = { dragged = null },
                    ) { change, _ ->
                        change.consume()
                        dragged = (change.position.x / size.width).coerceIn(0f, 1f)
                    }
                }
            },
    ) {
        val at = dragged ?: part
        bar(at, track, done)
        val thumb = Area(Size.thumbWidth.toPx(), Size.thumbHeight.toPx())
        drawRoundRect(
            done,
            Offset(at * (size.width - thumb.width), (size.height - thumb.height) / 2),
            thumb,
            CornerRadius(thumb.width / 2),
        )
    }
}

private fun DrawScope.bar(fraction: Float, track: Color, done: Color) {
    val height = Size.bar.toPx()
    val top = Offset(0f, (size.height - height) / 2)
    val round = CornerRadius(height / 2)
    drawRoundRect(track, top, Area(size.width, height), round)
    drawRoundRect(done, top, Area(size.width * fraction, height), round)
}
