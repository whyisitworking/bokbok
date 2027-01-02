package io.github.whyisitworking.bokbok.app.ui.voice

import android.content.res.Configuration
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.max
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.download
import io.github.whyisitworking.bokbok.app.downloads.megabytes
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.parts.BottomSheet
import io.github.whyisitworking.bokbok.app.ui.parts.IconAction
import io.github.whyisitworking.bokbok.app.ui.parts.ListRow
import io.github.whyisitworking.bokbok.app.ui.parts.MainButton
import io.github.whyisitworking.bokbok.app.ui.parts.SoftButton
import io.github.whyisitworking.bokbok.app.ui.parts.Tabs
import io.github.whyisitworking.bokbok.app.voice.EngineName
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import io.github.whyisitworking.bokbok.app.voice.builtInVoices
import io.github.whyisitworking.bokbok.app.voice.isBritish
import io.github.whyisitworking.bokbok.app.voice.ownVoices

class VoiceActions(
    val choose: (Voice) -> Unit,
    val hear: (Voice) -> Unit,
    val stop: () -> Unit,
    val get: (Download, Voice?) -> Unit,
    val mix: (Model) -> Unit,
    val addOwn: (Model) -> Unit,
    val close: () -> Unit,
)

@Composable
fun VoiceSheet(
    chosen: Voice,
    shelf: List<Voice>,
    downloads: Map<Download, DownloadState>,
    size: (Download) -> Long,
    canRunChatterbox: Boolean,
    hearing: String?,
    actions: VoiceActions,
) {
    var engine by rememberSaveable { mutableStateOf(chosen.model.engine) }
    var kitten by rememberSaveable {
        mutableStateOf(if (chosen.model.engine == EngineName.KITTEN) chosen.model else Model.PICO)
    }
    var chatterbox by rememberSaveable {
        mutableStateOf(if (chosen.model.engine == EngineName.CHATTERBOX) chosen.model else Model.CHATTERBOX)
    }
    var british by rememberSaveable { mutableStateOf(chosen.isBritish) }
    var tapped by rememberSaveable { mutableStateOf<String?>(null) }

    BottomSheet(stringResource(R.string.voice), onClose = actions.close) {
        Column(verticalArrangement = Arrangement.spacedBy(Space.s)) {
            Tabs(EngineName.entries, engine, { it.label }, { engine = it })
            if (engine == EngineName.CHATTERBOX && !canRunChatterbox) {
                Text(stringResource(R.string.too_old), style = MaterialTheme.typography.bodyLarge)
                return@Column
            }
            val model = when (engine) {
                EngineName.KITTEN -> kitten
                EngineName.KOKORO -> Model.KOKORO
                EngineName.CHATTERBOX -> chatterbox
            }
            Text(
                when (engine) {
                    EngineName.KITTEN -> stringResource(R.string.kitten_line)
                    EngineName.KOKORO -> stringResource(R.string.kokoro_line, builtInVoices(Model.KOKORO).size)
                    EngineName.CHATTERBOX ->
                        stringResource(if (model == Model.TURBO) R.string.turbo_line else R.string.chatterbox_line)
                },
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (engine != EngineName.KOKORO) {
                Tabs(Model.entries.filter { it.engine == engine }, model, { it.size }, {
                    if (engine == EngineName.KITTEN) kitten = it else chatterbox = it
                })
            }
            if (engine == EngineName.KOKORO) {
                val american = stringResource(R.string.american)
                val britishName = stringResource(R.string.british)
                Tabs(listOf(false, true), british, { if (it) britishName else american }, { british = it })
            }

            val mixes = shelf.filter { it.model == model && !it.isOwn }
            val voices = (ownVoices(model, shelf) + builtInVoices(model) + mixes).filter { model != Model.KOKORO || it.isBritish == british }
            val marked = voices.find { it.key == tapped } ?: voices.find { it.key == chosen.key }
                ?: voices.find { it.name == chosen.name } ?: voices.first()
            val download = model.download
            val isHere = download == null || downloads[download] == DownloadState.Ready
            // The sheet scrolls as well, so the list needs a height of its own.
            val listHeight = max(LocalWindowInfo.current.containerDpSize.height / 3, Size.row * 3)

            key(model, british) {
                Column(Modifier.heightIn(max = listHeight).verticalScroll(rememberScrollState())) {
                    voices.forEach { voice ->
                        VoiceRow(
                            voice,
                            isMarked = voice.key == marked.key,
                            isHeard = voice.key == hearing,
                            // Only a built-in voice has a sample in the app.
                            canHear = isHere || !(voice.isOwn || voice.isMix),
                            onClick = { if (isHere) actions.choose(voice) else tapped = voice.key },
                            onHear = { actions.hear(voice) },
                            onStop = actions.stop,
                        )
                    }
                    if (engine == EngineName.CHATTERBOX) {
                        ListRow(
                            stringResource(R.string.add_own_voice),
                            lead = R.drawable.ic_mic,
                            onClick = { actions.addOwn(model) },
                            end = { Icon(painterResource(R.drawable.ic_add), null, Modifier.size(Size.icon)) },
                        )
                    }
                }
            }

            // With Chatterbox its room stays, so that nothing moves between Nano and Turbo.
            if (download != null && (!isHere || engine == EngineName.CHATTERBOX)) {
                val isComing = when (downloads[download]) {
                    DownloadState.WaitingForWifi, DownloadState.Waiting, is DownloadState.Running -> true
                    else -> false
                }
                MainButton(
                    stringResource(R.string.get_size, model.title, megabytes(size(download))),
                    onClick = { actions.get(download, marked) },
                    icon = R.drawable.ic_download,
                    enabled = !isHere && !isComing,
                    modifier = Modifier.fillMaxWidth().then(
                        if (isHere) Modifier.alpha(0f).clearAndSetSemantics {} else Modifier,
                    ),
                )
            }
            if (isHere && model.canMix) {
                SoftButton(
                    stringResource(R.string.mix_two_voices),
                    onClick = { actions.mix(model) },
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
    }
}

@Composable
private fun VoiceRow(
    voice: Voice,
    isMarked: Boolean,
    isHeard: Boolean,
    canHear: Boolean,
    onClick: () -> Unit,
    onHear: () -> Unit,
    onStop: () -> Unit,
) {
    val selected = stringResource(R.string.selected)
    ListRow(
        voice.label,
        line = if (voice.isOwn) stringResource(R.string.your_own_voice_line) else null,
        lead = if (isMarked) R.drawable.ic_check else 0,
        onClick = onClick,
        end = {
            IconAction(
                if (isHeard) R.drawable.ic_stop else R.drawable.ic_play_arrow,
                if (isHeard) stringResource(R.string.stop_hearing) else stringResource(R.string.hear, voice.label),
                if (isHeard) onStop else onHear,
                enabled = canHear,
                atEnd = true,
            )
        },
        modifier = if (isMarked) Modifier.semantics { stateDescription = selected } else Modifier,
    )
}

@Preview(name = "Light")
@Preview(name = "Dark", uiMode = Configuration.UI_MODE_NIGHT_YES)
internal annotation class LightAndDark

@Composable
private fun PreviewSheet(
    chosen: Voice,
    ready: List<Download> = emptyList(),
    shelf: List<Voice> = emptyList(),
    canRunChatterbox: Boolean = true,
) = BokbokTheme {
    VoiceSheet(
        chosen,
        shelf,
        ready.associateWith { DownloadState.Ready },
        size = { 364_000_000L },
        canRunChatterbox = canRunChatterbox,
        hearing = null,
        actions = VoiceActions({}, {}, {}, { _, _ -> }, {}, {}, {}),
    )
}

@LightAndDark
@Composable
private fun KittenPreview() = PreviewSheet(builtInVoices(Model.PICO).first())

@LightAndDark
@Composable
private fun NanoPreview() = PreviewSheet(builtInVoices(Model.NANO).first())

@LightAndDark
@Composable
private fun KokoroPreview() = PreviewSheet(builtInVoices(Model.KOKORO).first())

@LightAndDark
@Composable
private fun KokoroReadyPreview() = PreviewSheet(builtInVoices(Model.KOKORO).first(), ready = listOf(Download.KOKORO))

@LightAndDark
@Composable
private fun ChatterboxPreview() = PreviewSheet(builtInVoices(Model.CHATTERBOX).first())

@LightAndDark
@Composable
private fun TurboPreview() = PreviewSheet(builtInVoices(Model.TURBO).first())

@LightAndDark
@Composable
private fun NotSupportedPreview() = PreviewSheet(
    Voice(Model.CHATTERBOX, "own-1", "Me", "me"),
    canRunChatterbox = false,
)

@LightAndDark
@Composable
private fun OwnVoicePreview() {
    val me = Voice(Model.CHATTERBOX, "own-1", "Me", "me")
    PreviewSheet(me, ready = listOf(Download.CHATTERBOX), shelf = listOf(me))
}
