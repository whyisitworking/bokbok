package io.github.whyisitworking.bokbok.app.ui.voice

import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.res.stringResource
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.parts.BottomSheet
import io.github.whyisitworking.bokbok.app.ui.parts.Tabs
import io.github.whyisitworking.bokbok.app.ui.parts.ValueSlider
import io.github.whyisitworking.bokbok.app.ui.parts.speedText
import kotlin.math.roundToInt

private val SPEEDS = listOf(0.8f, 1.0f, 1.2f, 1.5f, 2.0f)

@Composable
fun SpeedSheet(speed: Float, onChange: (Float) -> Unit, onClose: () -> Unit) {
    var shown by remember { mutableFloatStateOf(speed) }
    var isTouched by remember { mutableStateOf(false) }
    val change by rememberUpdatedState(onChange)
    val current by rememberUpdatedState(speed)
    LaunchedEffect(speed) { shown = speed }

    BottomSheet(
        stringResource(R.string.speed),
        onClose,
        beside = {
            Text(stringResource(R.string.speed_value, speedText(shown)), style = MaterialTheme.typography.titleLarge)
        },
    ) {
        ValueSlider(
            name = stringResource(R.string.speed),
            value = shown,
            range = 0.7f..2.0f,
            step = 0.1f,
            spoken = stringResource(R.string.speed_value, speedText(shown)),
            onChange = {
                shown = (it * 10).roundToInt() / 10f
                // A screen reader or a key changes it without a finger that could be lifted.
                if (!isTouched) change(shown)
            },
            // The slider does not say when the finger is lifted, so its touches are watched here without taking them.
            modifier = Modifier.pointerInput(Unit) {
                awaitEachGesture {
                    awaitFirstDown(requireUnconsumed = false, pass = PointerEventPass.Initial)
                    isTouched = true
                    do {
                        val event = awaitPointerEvent(PointerEventPass.Final)
                    } while (event.changes.any { it.pressed })
                    isTouched = false
                    if (shown != current) change(shown)
                }
            },
        )
        val values = SPEEDS.associateWith { stringResource(R.string.speed_value, speedText(it)) }
        Tabs(SPEEDS, shown, { values.getValue(it) }, {
            shown = it
            change(it)
        })
    }
}

@LightAndDark
@Composable
private fun SpeedPreview() = BokbokTheme { SpeedSheet(1.2f, {}, {}) }
