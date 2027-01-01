package io.github.whyisitworking.bokbok.app.ui.own

import android.content.res.Configuration
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalResources
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.tooling.preview.Preview
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.megabytes
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.parts.BottomSheet
import io.github.whyisitworking.bokbok.app.ui.parts.IconAction
import io.github.whyisitworking.bokbok.app.ui.parts.ListRow
import io.github.whyisitworking.bokbok.app.ui.parts.MainButton
import io.github.whyisitworking.bokbok.app.ui.parts.NameField
import io.github.whyisitworking.bokbok.app.ui.parts.NoticeCard
import io.github.whyisitworking.bokbok.app.ui.parts.ProgressLine
import io.github.whyisitworking.bokbok.app.ui.parts.RoundAction
import io.github.whyisitworking.bokbok.app.ui.parts.Screen
import io.github.whyisitworking.bokbok.app.ui.parts.SoftButton
import io.github.whyisitworking.bokbok.app.ui.parts.TickBox
import io.github.whyisitworking.bokbok.app.ui.parts.clock
import io.github.whyisitworking.bokbok.app.ui.parts.inWords
import io.github.whyisitworking.bokbok.app.voice.MAX_RECORDING_SECONDS
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.OwnStep
import io.github.whyisitworking.bokbok.app.voice.Voice
import kotlin.math.roundToInt
import kotlin.time.Duration.Companion.seconds

class OwnActions(
    val start: () -> Unit,
    val record: () -> Unit,
    val stop: () -> Unit,
    val hearRecording: () -> Unit,
    val make: (String) -> Unit,
    val hearVoice: (Voice) -> Unit,
    val stopHearing: () -> Unit,
    val use: (Voice) -> Unit,
    val back: () -> Unit,
    val openAndroidSettings: () -> Unit,
    /** Starts, or starts again, what is still to be downloaded. */
    val get: () -> Unit = {},
)

/** @param hearing The key of what is heard now: on these screens, only the recording or the new voice. */
@Composable
fun OwnVoiceScreens(
    step: OwnStep,
    megabytesToGet: Int,
    hearing: String?,
    isMicrophoneRefused: Boolean,
    actions: OwnActions,
) {
    // Outside the steps, so that the name stays when no voice could be made and the person reads again.
    val defaultName = stringResource(R.string.own_default_name)
    var name by rememberSaveable { mutableStateOf(defaultName) }
    when (step) {
        OwnStep.Start -> StartScreen(megabytesToGet, actions)
        is OwnStep.Read -> ReadScreen(step.problem, null, isMicrophoneRefused, actions)
        is OwnStep.Recording -> ReadScreen(null, step.seconds, isMicrophoneRefused, actions)
        is OwnStep.Listen -> ListenScreen(step.seconds, name, { name = it }, hearing != null, actions)
        is OwnStep.Downloading -> DownloadingScreen(step, megabytesToGet, actions)
        is OwnStep.Making -> MakingScreen(step.name, actions)
        is OwnStep.Ready -> ReadyScreen(step.voice, hearing != null, actions)
    }
}

@Composable
private fun StartScreen(megabytesToGet: Int, actions: OwnActions) {
    // Not saved: the box is empty each time.
    var isAgreed by remember { mutableStateOf(false) }
    Screen(
        stringResource(R.string.own_title),
        onBack = actions.back,
        bottom = {
            TickBox(stringResource(R.string.own_consent), isAgreed, { isAgreed = it })
            MainButton(stringResource(R.string.start), actions.start, enabled = isAgreed, modifier = Modifier.fillMaxWidth())
        },
        content = {
            Text(stringResource(R.string.own_intro), style = MaterialTheme.typography.titleLarge)
            Column {
                ListRow(stringResource(R.string.own_stays), stringResource(R.string.own_stays_line), R.drawable.ic_lock)
                ListRow(stringResource(R.string.own_reading), stringResource(R.string.own_reading_line), R.drawable.ic_timer)
                if (megabytesToGet > 0) {
                    ListRow(
                        stringResource(R.string.own_download, megabytesToGet),
                        stringResource(R.string.own_download_line),
                        R.drawable.ic_download,
                    )
                }
            }
        },
    )
}

/** Before and during the recording. [recorded]: how many seconds there are, or null if it does not record. */
@Composable
private fun ReadScreen(problem: OwnStep.Problem?, recorded: Float?, isMicrophoneRefused: Boolean, actions: OwnActions) {
    // The sheet can be closed, and comes back with the next tap on Record.
    var isSheetClosed by remember { mutableStateOf(false) }
    val record = {
        isSheetClosed = false
        actions.record()
    }
    Screen(
        stringResource(R.string.own_read_title),
        onBack = actions.back,
        bottom = {
            if (problem != null) NoticeCard(problemText(problem))
            if (recorded != null) ProgressLine(recorded / MAX_RECORDING_SECONDS)
            Column(
                Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(Space.l),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Text(
                    if (recorded == null) stringResource(R.string.own_hold) else clock(recorded.toInt().seconds),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                if (recorded != null) {
                    RoundAction(R.drawable.ic_stop, stringResource(R.string.stop), actions.stop)
                } else {
                    val label = if (problem == null) R.string.record else R.string.record_again
                    RoundAction(R.drawable.ic_mic, stringResource(label), record)
                }
            }
        },
        content = { Text(stringResource(R.string.own_read_text), style = MaterialTheme.typography.headlineSmall) },
    )
    if (isMicrophoneRefused && !isSheetClosed) {
        BottomSheet(stringResource(R.string.mic_title), onClose = { isSheetClosed = true }) {
            Text(stringResource(R.string.mic_text), style = MaterialTheme.typography.bodyLarge)
            MainButton(
                stringResource(R.string.open_android_settings),
                actions.openAndroidSettings,
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}

@Composable
private fun problemText(problem: OwnStep.Problem): String = when (problem) {
    is OwnStep.Problem.TooShort ->
        stringResource(R.string.own_short, inWords(LocalResources.current, problem.seconds.seconds))
    OwnStep.Problem.NoSound -> stringResource(R.string.own_no_sound)
    OwnStep.Problem.NoVoice -> stringResource(R.string.own_failed)
}

@Composable
private fun ListenScreen(
    recorded: Float,
    name: String,
    onName: (String) -> Unit,
    isHearing: Boolean,
    actions: OwnActions,
) {
    Screen(
        stringResource(R.string.own_listen_title),
        onBack = actions.back,
        content = {
            ListRow(
                stringResource(R.string.own_recording),
                inWords(LocalResources.current, recorded.roundToInt().seconds),
                R.drawable.ic_mic,
                end = { HearButton(isHearing, R.string.own_listen, actions.hearRecording, actions.stopHearing) },
            )
            NameField(stringResource(R.string.name), name, onName)
            MainButton(
                stringResource(R.string.make_my_voice),
                { actions.make(name) },
                enabled = name.isNotBlank(),
                modifier = Modifier.fillMaxWidth(),
            )
            // Back to the text, as at the start, so that the person can get ready.
            SoftButton(
                stringResource(R.string.record_again),
                actions.start,
                R.drawable.ic_mic,
                modifier = Modifier.fillMaxWidth(),
            )
        },
    )
}

@Composable
private fun HearButton(isHearing: Boolean, label: Int, hear: () -> Unit, stop: () -> Unit) {
    if (isHearing) {
        IconAction(R.drawable.ic_stop, stringResource(R.string.stop_hearing), stop, atEnd = true)
    } else {
        IconAction(R.drawable.ic_play_arrow, stringResource(label), hear, atEnd = true)
    }
}

@Composable
private fun DownloadingScreen(step: OwnStep.Downloading, megabytesToGet: Int, actions: OwnActions) {
    WaitingScreen(actions.back) {
        val held = step.held
        val progress = if (step.total > 0) step.received.toFloat() / step.total else 0f
        if (held == null) {
            Text(stringResource(R.string.downloading), style = MaterialTheme.typography.headlineMedium)
            ProgressLine(progress)
            Text(
                stringResource(R.string.own_downloading_line, megabytes(step.received), megabytes(step.total)),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        } else {
            Held(held.first, held.second, progress, megabytesToGet, actions.get)
        }
    }
}

/** The same words as for the other downloads, and a way on where it does not go on by itself. */
@Composable
private fun Held(download: Download, state: DownloadState, progress: Float, megabytesToGet: Int, get: () -> Unit) {
    val title = download.title
    val words = when (state) {
        DownloadState.WaitingForWifi -> stringResource(R.string.starts_on_wifi, title)
        DownloadState.Waiting -> stringResource(R.string.download_waits, title)
        is DownloadState.Stopped ->
            stringResource(R.string.download_stopped, title, megabytes(state.received), megabytes(state.total))
        is DownloadState.NoSpace ->
            stringResource(R.string.no_space_text, title, megabytes(state.needed), megabytes(state.free))
        else -> null
    }
    if (words != null) Text(words, style = MaterialTheme.typography.titleLarge)
    ProgressLine(progress)
    if (state is DownloadState.Stopped || state is DownloadState.NoSpace) {
        SoftButton(stringResource(R.string.try_again), get, R.drawable.ic_refresh, modifier = Modifier.fillMaxWidth())
    }
    // Not asked for: the question about mobile data was closed without an answer.
    if (state == DownloadState.Absent) {
        SoftButton(
            // It can be two downloads, so it names neither.
            stringResource(R.string.get_mb, megabytesToGet),
            get,
            R.drawable.ic_download,
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

@Composable
private fun MakingScreen(name: String, actions: OwnActions) {
    val view = LocalView.current
    DisposableEffect(view) {
        view.keepScreenOn = true
        onDispose { view.keepScreenOn = false }
    }
    WaitingScreen(actions.back) {
        Text(stringResource(R.string.own_making, name), style = MaterialTheme.typography.headlineMedium)
        // The library does not say how far it is.
        LinearProgressIndicator(Modifier.fillMaxWidth().height(Size.bar))
        Text(
            stringResource(R.string.keep_open),
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

/** A screen with its parts in the middle. */
@Composable
private fun WaitingScreen(onBack: () -> Unit, content: @Composable () -> Unit) {
    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.surface) {
        // The insets are taken here, so that the height below is the one that is seen.
        BoxWithConstraints(Modifier.safeDrawingPadding()) {
            val room = maxHeight - Size.topBar - Space.s - Space.xl
            Screen(
                stringResource(R.string.own_title),
                onBack = onBack,
                content = {
                    Column(
                        Modifier.fillMaxWidth().heightIn(min = room),
                        verticalArrangement = Arrangement.spacedBy(Space.l, Alignment.CenterVertically),
                    ) { content() }
                },
            )
        }
    }
}

@Composable
private fun ReadyScreen(voice: Voice, isHearing: Boolean, actions: OwnActions) {
    Screen(
        stringResource(R.string.own_title),
        onBack = actions.back,
        content = {
            Text(stringResource(R.string.own_ready, voice.label), style = MaterialTheme.typography.headlineMedium)
            ListRow(
                stringResource(R.string.own_hear),
                stringResource(R.string.own_hear_line),
                R.drawable.ic_graphic_eq,
                end = { HearButton(isHearing, R.string.own_hear_button, { actions.hearVoice(voice) }, actions.stopHearing) },
            )
            MainButton(stringResource(R.string.use_this_voice), { actions.use(voice) }, modifier = Modifier.fillMaxWidth())
        },
    )
}

@Preview(name = "Light", widthDp = 390, heightDp = 800)
@Preview(name = "Dark", widthDp = 390, heightDp = 800, uiMode = Configuration.UI_MODE_NIGHT_YES)
private annotation class BothThemes

@Composable
private fun Shown(step: OwnStep, megabytesToGet: Int = 762, isMicrophoneRefused: Boolean = false) {
    val actions = OwnActions({}, {}, {}, {}, {}, {}, {}, {}, {}, {})
    BokbokTheme { OwnVoiceScreens(step, megabytesToGet, null, isMicrophoneRefused, actions) }
}

@BothThemes
@Composable
private fun StartPreview() = Shown(OwnStep.Start)

@BothThemes
@Composable
private fun ReadPreview() = Shown(OwnStep.Read())

@BothThemes
@Composable
private fun RecordingPreview() = Shown(OwnStep.Recording(9f))

@BothThemes
@Composable
private fun TooShortPreview() = Shown(OwnStep.Read(OwnStep.Problem.TooShort(4)))

@BothThemes
@Composable
private fun NoSoundPreview() = Shown(OwnStep.Read(OwnStep.Problem.NoSound))

@BothThemes
@Composable
private fun NoVoicePreview() = Shown(OwnStep.Read(OwnStep.Problem.NoVoice))

@BothThemes
@Composable
private fun MicrophoneRefusedPreview() = Shown(OwnStep.Read(), isMicrophoneRefused = true)

@BothThemes
@Composable
private fun ListenPreview() = Shown(OwnStep.Listen(16f))

@BothThemes
@Composable
private fun DownloadingPreview() = Shown(OwnStep.Downloading(300_000_000, 762_000_000))

@BothThemes
@Composable
private fun MakingPreview() = Shown(OwnStep.Making("Me"))

@BothThemes
@Composable
private fun ReadyPreview() = Shown(OwnStep.Ready(Voice(Model.CHATTERBOX, "own-1", "Me", "own-1.cbv")))
