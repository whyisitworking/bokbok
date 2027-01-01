package io.github.whyisitworking.bokbok.app.ui.save

import android.Manifest
import android.content.res.Configuration
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.selection.toggleable
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalResources
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.tooling.preview.Preview
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.save.SaveRequest
import io.github.whyisitworking.bokbok.app.save.SaveState
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.page.TakesFirstFocus
import io.github.whyisitworking.bokbok.app.ui.parts.BottomSheet
import io.github.whyisitworking.bokbok.app.ui.parts.IconAction
import io.github.whyisitworking.bokbok.app.ui.parts.LinkButton
import io.github.whyisitworking.bokbok.app.ui.parts.ListRow
import io.github.whyisitworking.bokbok.app.ui.parts.MainButton
import io.github.whyisitworking.bokbok.app.ui.parts.NameField
import io.github.whyisitworking.bokbok.app.ui.parts.ProgressLine
import io.github.whyisitworking.bokbok.app.ui.parts.SoftButton
import io.github.whyisitworking.bokbok.app.ui.parts.Tabs
import io.github.whyisitworking.bokbok.app.ui.parts.inWords
import kotlin.math.roundToInt
import kotlin.time.Duration
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds

class SaveActions(
    val save: (SaveRequest) -> Unit,
    val cancel: () -> Unit,
    val close: () -> Unit,
    val hear: (String) -> Unit,
    val stopHearing: () -> Unit,
    val share: (List<String>) -> Unit,
    val freeSpace: () -> Unit,
)

/** One sheet through all states. [chapter] is null for a text. [total] is the length, estimated. */
@Composable
fun SaveSheet(
    state: SaveState,
    suggestedName: String,
    chapter: Int?,
    total: Duration,
    m4a: Boolean,
    captions: Boolean,
    hearing: String?,
    actions: SaveActions,
) {
    var name by rememberSaveable(suggestedName) { mutableStateOf(suggestedName) }
    var isM4a by rememberSaveable(m4a) { mutableStateOf(m4a) }
    var hasCaptions by rememberSaveable(captions) { mutableStateOf(captions) }
    var isRefused by remember { mutableStateOf(false) }
    val save = { actions.save(SaveRequest(name, isM4a, hasCaptions)) }
    // Android 8 and 9 write into Download only with a permission.
    val askThenSave = if (Build.VERSION.SDK_INT >= 29) {
        save
    } else {
        val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
            isRefused = !it
            if (it) save()
        }
        val ask = { launcher.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE) }
        ask
    }
    val title = when (state) {
        SaveState.None ->
            if (chapter == null) stringResource(R.string.save_audio) else stringResource(R.string.save_chapter, chapter)
        is SaveState.Making -> stringResource(R.string.saving)
        is SaveState.Done -> stringResource(R.string.saved)
        is SaveState.Full, SaveState.Failed -> stringResource(R.string.not_saved)
    }
    BottomSheet(title, actions.close, canClose = state !is SaveState.Making) {
        when (state) {
            SaveState.None -> {
                Box {
                    TakesFirstFocus()
                    NameField(stringResource(R.string.name), name, { name = it })
                }
                Tabs(
                    listOf(true, false),
                    isM4a,
                    { stringResource(if (it) R.string.m4a else R.string.wav) },
                    { isM4a = it },
                )
                CaptionsSwitch(hasCaptions) { hasCaptions = it }
                if (isRefused) Text(stringResource(R.string.save_permission), style = MaterialTheme.typography.bodyMedium)
                val button = if (chapter == null) {
                    stringResource(R.string.save)
                } else {
                    stringResource(R.string.save_minutes, stringResource(R.string.min_short, wholeMinutes(total).coerceAtLeast(1)))
                }
                MainButton(button, askThenSave, R.drawable.ic_download, modifier = Modifier.fillMaxWidth())
            }

            is SaveState.Making -> {
                ProgressLine(if (state.total.isPositive()) (state.made / state.total).toFloat() else 0f)
                Row(horizontalArrangement = Arrangement.spacedBy(Space.m), verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        if (state.total < 2.minutes) {
                            stringResource(R.string.saving_line_short)
                        } else {
                            stringResource(R.string.saving_line, state.made.inWholeMinutes.toInt(), wholeMinutes(state.total))
                        },
                        Modifier.weight(1f),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    LinkButton(stringResource(R.string.cancel), actions.cancel)
                }
            }

            is SaveState.Done -> {
                Text(
                    stringResource(R.string.saved_where),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Column {
                    val isHeard = hearing == state.audio
                    ListRow(
                        title = state.name,
                        line = stringResource(
                            if (state.m4a) R.string.saved_m4a else R.string.saved_wav,
                            inWords(LocalResources.current, state.length),
                        ),
                        lead = R.drawable.ic_audio_file,
                        end = {
                            IconAction(
                                if (isHeard) R.drawable.ic_stop else R.drawable.ic_play_arrow,
                                stringResource(if (isHeard) R.string.stop_hearing else R.string.play_audio),
                                { if (isHeard) actions.stopHearing() else actions.hear(state.audio) },
                                atEnd = true,
                            )
                        },
                    )
                    if (state.captions != null) {
                        ListRow(stringResource(R.string.captions), stringResource(R.string.srt), R.drawable.ic_closed_caption)
                    }
                }
                MainButton(
                    stringResource(R.string.share),
                    { actions.share(listOfNotNull(state.audio, state.captions)) },
                    R.drawable.ic_share,
                    modifier = Modifier.fillMaxWidth(),
                )
            }

            is SaveState.Full -> {
                Text(
                    stringResource(
                        R.string.not_saved_full, state.made.inWholeMinutes.toInt(), wholeMinutes(state.total),
                    ),
                    style = MaterialTheme.typography.bodyLarge,
                )
                MainButton(stringResource(R.string.free_up_space), actions.freeSpace, modifier = Modifier.fillMaxWidth())
                SoftButton(
                    stringResource(R.string.try_again), askThenSave, R.drawable.ic_refresh,
                    modifier = Modifier.fillMaxWidth(),
                )
            }

            SaveState.Failed -> {
                Text(stringResource(R.string.not_saved_failed), style = MaterialTheme.typography.bodyLarge)
                MainButton(
                    stringResource(R.string.try_again), askThenSave, R.drawable.ic_refresh,
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
    }
}

private fun wholeMinutes(time: Duration) = (time.inWholeSeconds / 60.0).roundToInt()

/** Like SwitchRow, which has no place for the icon. */
@Composable
private fun CaptionsSwitch(isOn: Boolean, onChange: (Boolean) -> Unit) {
    ListRow(
        title = stringResource(R.string.captions),
        line = stringResource(R.string.captions_line),
        lead = R.drawable.ic_closed_caption,
        modifier = Modifier.toggleable(value = isOn, role = Role.Switch, onValueChange = onChange),
        end = {
            Switch(
                checked = isOn,
                onCheckedChange = null,
                colors = SwitchDefaults.colors(
                    uncheckedTrackColor = MaterialTheme.colorScheme.outline,
                    uncheckedBorderColor = MaterialTheme.colorScheme.outline,
                    uncheckedThumbColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                ),
            )
        },
    )
}

@Preview(name = "light")
@Preview(name = "dark", uiMode = Configuration.UI_MODE_NIGHT_YES)
private annotation class LightAndDark

@Composable
private fun Shown(state: SaveState, name: String = "Welcome back to the channel", chapter: Int? = null) {
    BokbokTheme {
        SaveSheet(state, name, chapter, 12.minutes, true, chapter == null, null, SaveActions({}, {}, {}, {}, {}, {}, {}))
    }
}

@LightAndDark
@Composable
private fun SavePreview() = Shown(SaveState.None)

@LightAndDark
@Composable
private fun SaveBookPreview() = Shown(SaveState.None, "Alice in Wonderland, chapter 1", 1)

@LightAndDark
@Composable
private fun SavingPreview() = Shown(SaveState.Making(128.seconds, 3.minutes))

@LightAndDark
@Composable
private fun SavedPreview() =
    Shown(SaveState.Done("Welcome back to the channel", true, 3.minutes, "content://audio", "content://captions"))

@LightAndDark
@Composable
private fun SaveFailedPreview() = Shown(SaveState.Full(2.minutes, 3.minutes))
