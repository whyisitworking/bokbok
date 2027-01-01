package io.github.whyisitworking.bokbok.app.ui.settings

import android.content.Context
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.megabytes
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.parts.IconAction
import io.github.whyisitworking.bokbok.app.ui.parts.ListRow
import io.github.whyisitworking.bokbok.app.ui.parts.ProgressLine
import io.github.whyisitworking.bokbok.app.ui.parts.Screen
import io.github.whyisitworking.bokbok.app.ui.parts.SoftButton
import io.github.whyisitworking.bokbok.app.ui.parts.SwitchRow
import io.github.whyisitworking.bokbok.app.ui.parts.Tabs
import io.github.whyisitworking.bokbok.app.ui.recent.FixedScreen
import io.github.whyisitworking.bokbok.app.ui.recent.LightAndDark
import io.github.whyisitworking.bokbok.app.voice.EngineOptions
import io.github.whyisitworking.bokbok.app.voice.Method
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice

class SettingsActions(
    val downloads: () -> Unit,
    val advanced: () -> Unit,
    val report: () -> Unit,
    val about: () -> Unit,
    val back: () -> Unit,
)

@Composable
fun SettingsScreen(bytesOnPhone: Long, actions: SettingsActions) {
    Screen(
        stringResource(R.string.settings),
        actions.back,
        bottom = { Line(stringResource(R.string.settings_privacy)) },
        content = {
            Column {
                ListRow(
                    stringResource(R.string.downloads_and_voices),
                    stringResource(R.string.on_this_phone, megabytes(bytesOnPhone)),
                    R.drawable.ic_download,
                    actions.downloads,
                )
                ListRow(stringResource(R.string.advanced), stringResource(R.string.advanced_line), R.drawable.ic_tune, actions.advanced)
                ListRow(stringResource(R.string.report), stringResource(R.string.report_line), R.drawable.ic_flag, actions.report)
                ListRow(stringResource(R.string.about), stringResource(R.string.about_line), R.drawable.ic_info, actions.about)
            }
        },
    )
}

@Composable
fun DownloadsScreen(
    states: Map<Download, DownloadState>,
    size: (Download) -> Long,
    picoSize: Long,
    shelf: List<Voice>,
    onGet: (Download) -> Unit,
    onCancel: (Download) -> Unit,
    onDelete: (Download) -> Unit,
    onDeleteVoice: (Voice) -> Unit,
    onBack: () -> Unit,
) {
    Screen(
        stringResource(R.string.downloads_and_voices),
        onBack,
        content = {
            Column {
                ListRow(Model.PICO.title, stringResource(R.string.mb_in_app, megabytes(picoSize)))
                Download.entries.forEach { download ->
                    DownloadRow(download, states[download] ?: DownloadState.Absent, size(download), onGet, onCancel, onDelete)
                }
            }
            if (shelf.isNotEmpty()) {
                Column(verticalArrangement = Arrangement.spacedBy(Space.s)) {
                    Heading(stringResource(R.string.your_voices))
                    Column {
                        shelf.forEach { voice ->
                            ListRow(
                                voice.label,
                                if (voice.isOwn) stringResource(R.string.made_here)
                                else stringResource(R.string.mix_line, voice.model.title),
                                end = {
                                    IconAction(
                                        R.drawable.ic_delete,
                                        stringResource(R.string.delete_voice, voice.label),
                                        { onDeleteVoice(voice) },
                                        atEnd = true,
                                    )
                                },
                            )
                        }
                    }
                }
            }
        },
    )
}

@Composable
private fun DownloadRow(
    download: Download,
    state: DownloadState,
    size: Long,
    onGet: (Download) -> Unit,
    onCancel: (Download) -> Unit,
    onDelete: (Download) -> Unit,
) {
    val title = download.title
    val line = when (state) {
        DownloadState.WaitingForWifi -> stringResource(R.string.starts_on_wifi, title)
        DownloadState.Waiting -> stringResource(R.string.download_waits, title)
        is DownloadState.Stopped ->
            stringResource(R.string.download_stopped, title, megabytes(state.received), megabytes(state.total))
        is DownloadState.NoSpace ->
            stringResource(R.string.no_space_text, title, megabytes(state.needed), megabytes(state.free))
        else -> stringResource(R.string.mb, megabytes(size))
    }
    Column {
        ListRow(
            title,
            line,
            end = {
                when (state) {
                    DownloadState.Ready -> IconAction(
                        R.drawable.ic_delete, stringResource(R.string.delete_what, title), { onDelete(download) }, atEnd = true,
                    )
                    DownloadState.WaitingForWifi, DownloadState.Waiting, is DownloadState.Running -> IconAction(
                        R.drawable.ic_close, stringResource(R.string.cancel_download), { onCancel(download) }, atEnd = true,
                    )
                    DownloadState.Absent, is DownloadState.Stopped, is DownloadState.NoSpace -> IconAction(
                        R.drawable.ic_download,
                        if (download == Download.VOICE_MAKER) stringResource(R.string.get_voice_maker)
                        else stringResource(R.string.get, title),
                        { onGet(download) },
                        atEnd = true,
                    )
                }
            },
        )
        if (state is DownloadState.Running) {
            ProgressLine(
                if (state.total > 0) state.received.toFloat() / state.total else 0f,
                Modifier.padding(bottom = Space.s),
            )
        }
    }
}

@Composable
fun AdvancedScreen(
    options: EngineOptions,
    showsGpu: Boolean,
    showsChatterbox: Boolean,
    onChange: (EngineOptions) -> Unit,
    onBack: () -> Unit,
) {
    Screen(
        stringResource(R.string.advanced),
        onBack,
        bottom = {
            SoftButton(stringResource(R.string.defaults), { onChange(EngineOptions()) }, modifier = Modifier.fillMaxWidth())
        },
        content = {
            Column(verticalArrangement = Arrangement.spacedBy(Space.s)) {
                if (showsGpu) {
                    SwitchRow(
                        stringResource(R.string.use_gpu), stringResource(R.string.use_gpu_line), options.gpu,
                        { onChange(options.copy(gpu = it)) },
                    )
                }
                Heading(stringResource(R.string.kitten_and_kokoro))
                SwitchRow(
                    stringResource(R.string.fast_mode), stringResource(R.string.fast_mode_line), options.fast,
                    { onChange(options.copy(fast = it)) },
                )
                if (showsChatterbox) {
                    Heading(stringResource(R.string.chatterbox))
                    Tabs(
                        Method.entries,
                        options.method,
                        { method ->
                            stringResource(
                                when (method) {
                                    Method.FAST -> R.string.method_fast
                                    Method.BALANCED -> R.string.method_balanced
                                    Method.ORIGINAL -> R.string.method_original
                                },
                            )
                        },
                        { onChange(options.copy(method = it)) },
                    )
                    Line(stringResource(R.string.method_line))
                    SwitchRow(
                        stringResource(R.string.watermark), stringResource(R.string.watermark_line), options.watermark,
                        { onChange(options.copy(watermark = it)) },
                    )
                }
            }
        },
    )
}

@Composable
fun AboutScreen(version: String, onLicences: () -> Unit, onPrivacy: () -> Unit, onSource: () -> Unit, onBack: () -> Unit) {
    Screen(
        stringResource(R.string.about),
        onBack,
        content = {
            Text(stringResource(R.string.about_version, version), style = MaterialTheme.typography.titleLarge)
            Text(stringResource(R.string.about_engines), style = MaterialTheme.typography.bodyLarge)
            Column {
                ListRow(stringResource(R.string.licences), onClick = onLicences)
                ListRow(stringResource(R.string.privacy), onClick = onPrivacy)
                ListRow(stringResource(R.string.source_code), onClick = onSource)
            }
        },
    )
}

/** Licences and privacy. Lazy, by paragraph: the licences are too long to be laid out in one piece. */
@Composable
fun TextScreen(title: String, text: String, onBack: () -> Unit) {
    val paragraphs = remember(text) { text.split("\n\n") }
    FixedScreen(title, onBack) {
        LazyColumn(
            Modifier.weight(1f).fillMaxWidth(),
            contentPadding = PaddingValues(start = Space.l, top = Space.s, end = Space.l, bottom = Space.xl),
            verticalArrangement = Arrangement.spacedBy(Space.l),
        ) {
            items(paragraphs) { Text(it, style = MaterialTheme.typography.bodyMedium) }
        }
    }
}

/** The text of the licences screen: the library's, then those of the app's own parts. */
fun licencesText(context: Context): String {
    val own = context.assets.list("licences").orEmpty().sorted().map { name ->
        context.assets.open("licences/$name").use { it.readBytes().decodeToString() }
    }
    return (listOf(BokbokTts.licences(context)) + own).joinToString("\n\n")
}

@Composable
private fun Heading(text: String) {
    Text(text, Modifier.semantics { heading() }, style = MaterialTheme.typography.titleMedium)
}

@Composable
private fun Line(text: String) {
    Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

@LightAndDark
@Composable
private fun SettingsPreview() = BokbokTheme {
    SettingsScreen(549_000_000, SettingsActions({}, {}, {}, {}, {}))
}

@LightAndDark
@Composable
private fun DownloadsPreview() = BokbokTheme {
    DownloadsScreen(
        mapOf(
            Download.MINI to DownloadState.Running(142_000_000, 355_000_000),
            Download.KOKORO to DownloadState.WaitingForWifi,
            Download.CHATTERBOX to DownloadState.Ready,
        ),
        { 95_000_000 },
        55_000_000,
        listOf(Voice(Model.CHATTERBOX, "own-1", "Me", "own-1"), Voice(Model.PICO, "otis:70+eleanor:30", "Otis and Eleanor")),
        {}, {}, {}, {}, {},
    )
}

@LightAndDark
@Composable
private fun AdvancedPreview() = BokbokTheme {
    AdvancedScreen(EngineOptions(), showsGpu = true, showsChatterbox = true, {}, {})
}

@LightAndDark
@Composable
private fun AdvancedShortPreview() = BokbokTheme {
    AdvancedScreen(EngineOptions(), showsGpu = false, showsChatterbox = false, {}, {})
}

@LightAndDark
@Composable
private fun AboutPreview() = BokbokTheme {
    AboutScreen("1.0", {}, {}, {}, {})
}

@LightAndDark
@Composable
private fun TextPreview() = BokbokTheme {
    TextScreen(stringResource(R.string.privacy), stringResource(R.string.privacy_text), {})
}
