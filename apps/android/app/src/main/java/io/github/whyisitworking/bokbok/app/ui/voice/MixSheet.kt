package io.github.whyisitworking.bokbok.app.ui.voice

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.parts.BottomSheet
import io.github.whyisitworking.bokbok.app.ui.parts.IconAction
import io.github.whyisitworking.bokbok.app.ui.parts.MainButton
import io.github.whyisitworking.bokbok.app.ui.parts.NameField
import io.github.whyisitworking.bokbok.app.ui.parts.SmallButton
import io.github.whyisitworking.bokbok.app.ui.parts.ValueSlider
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import io.github.whyisitworking.bokbok.app.voice.builtInVoices
import kotlin.math.roundToInt

/** [share] is the part of [second], 10 to 90. */
fun mixName(first: Voice, second: Voice, share: Int): String = "${first.name}:${100 - share}+${second.name}:$share"

@Composable
fun MixSheet(
    model: Model,
    hearing: String?,
    onHear: (Voice) -> Unit,
    onStop: () -> Unit,
    onUse: (Voice) -> Unit,
    onClose: () -> Unit,
) {
    val voices = builtInVoices(model)
    var firstName by rememberSaveable(model) { mutableStateOf(voices[0].name) }
    var secondName by rememberSaveable(model) { mutableStateOf(voices[1].name) }
    var share by rememberSaveable { mutableIntStateOf(50) }
    var typed by rememberSaveable { mutableStateOf<String?>(null) }

    val first = voices.first { it.name == firstName }
    val second = voices.first { it.name == secondName }
    val name = typed ?: stringResource(R.string.mix_name, first.label, second.label)
    val mix = Voice(model, mixName(first, second, share), name.trim())
    val isTwo = first != second

    BottomSheet(stringResource(R.string.mix_two_voices), onClose) {
        Row(horizontalArrangement = Arrangement.spacedBy(Space.s)) {
            VoicePicker(stringResource(R.string.first_voice), first, voices) { firstName = it.name }
            VoicePicker(stringResource(R.string.second_voice), second, voices) { secondName = it.name }
        }
        ValueSlider(
            name = stringResource(R.string.share_of, second.label),
            value = share.toFloat(),
            range = 10f..90f,
            step = 10f,
            spoken = stringResource(R.string.percent, share),
            onChange = { share = (it / 10).roundToInt() * 10 },
        )
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(stringResource(R.string.percent, 100 - share), style = MaterialTheme.typography.bodyLarge)
            Spacer(Modifier.weight(1f))
            val isHeard = hearing == mix.key
            IconAction(
                if (isHeard) R.drawable.ic_stop else R.drawable.ic_play_arrow,
                stringResource(if (isHeard) R.string.stop_hearing else R.string.hear_mix),
                { if (isHeard) onStop() else onHear(mix) },
                enabled = isTwo,
            )
            Spacer(Modifier.weight(1f))
            Text(stringResource(R.string.percent, share), style = MaterialTheme.typography.bodyLarge)
        }
        NameField(stringResource(R.string.name), name, { typed = it })
        MainButton(
            stringResource(R.string.use_this_voice),
            onClick = { onUse(mix) },
            enabled = isTwo && name.isNotBlank(),
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

@Composable
private fun VoicePicker(which: String, chosen: Voice, voices: List<Voice>, onChoose: (Voice) -> Unit) {
    var isOpen by remember { mutableStateOf(false) }
    Box {
        SmallButton(chosen.label, { isOpen = true }, Modifier.semantics { stateDescription = which })
        DropdownMenu(expanded = isOpen, onDismissRequest = { isOpen = false }) {
            voices.forEach { voice ->
                DropdownMenuItem(
                    text = { Text(voice.label) },
                    onClick = {
                        onChoose(voice)
                        isOpen = false
                    },
                )
            }
        }
    }
}

@LightAndDark
@Composable
private fun MixPreview() = BokbokTheme { MixSheet(Model.NANO, null, {}, {}, {}, {}) }
