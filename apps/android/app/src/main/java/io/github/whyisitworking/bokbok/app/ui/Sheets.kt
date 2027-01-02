package io.github.whyisitworking.bokbok.app.ui

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.whyisitworking.bokbok.ChatterboxTts
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.Wiring
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.download
import io.github.whyisitworking.bokbok.app.downloads.spaceNeeded
import io.github.whyisitworking.bokbok.app.page.PageState
import io.github.whyisitworking.bokbok.app.page.Sheet
import io.github.whyisitworking.bokbok.app.save.SaveState
import io.github.whyisitworking.bokbok.app.save.suggestedName
import io.github.whyisitworking.bokbok.app.ui.save.SaveActions
import io.github.whyisitworking.bokbok.app.ui.save.SaveSheet
import io.github.whyisitworking.bokbok.app.ui.sheets.ChaptersSheet
import io.github.whyisitworking.bokbok.app.ui.sheets.DeleteDownloadSheet
import io.github.whyisitworking.bokbok.app.ui.sheets.DeleteVoiceSheet
import io.github.whyisitworking.bokbok.app.ui.sheets.FileProblemSheet
import io.github.whyisitworking.bokbok.app.ui.sheets.OnlyLinkSheet
import io.github.whyisitworking.bokbok.app.ui.sheets.SleepSheet
import io.github.whyisitworking.bokbok.app.ui.voice.DamagedSheet
import io.github.whyisitworking.bokbok.app.ui.voice.MixSheet
import io.github.whyisitworking.bokbok.app.ui.voice.MobileDataSheet
import io.github.whyisitworking.bokbok.app.ui.voice.NoSpaceSheet
import io.github.whyisitworking.bokbok.app.ui.voice.SpeedSheet
import io.github.whyisitworking.bokbok.app.ui.voice.VoiceActions
import io.github.whyisitworking.bokbok.app.ui.voice.VoiceSheet
import io.github.whyisitworking.bokbok.app.voice.DEFAULT_VOICE
import kotlinx.coroutines.launch

/** The sheet that lies over whichever screen is shown. */
@Composable
fun AppSheets(app: Wiring, openFile: () -> Unit, showDownloads: () -> Unit, addOwn: () -> Unit) {
    val page by app.page.state.collectAsStateWithLifecycle()
    val saving by app.saver.state.collectAsStateWithLifecycle()
    val close = {
        app.previews.stop()
        app.page.show(null)
    }
    // A save that runs is shown, whatever else was asked for: the app may have been left and opened again.
    if (saving != SaveState.None || page.sheet == Sheet.Save) {
        Saving(app, page, saving, close, showDownloads)
        return
    }
    when (val sheet = page.sheet) {
        null, Sheet.Save -> Unit
        Sheet.Voices -> Voices(app, page, close, addOwn)
        is Sheet.Mix -> {
            val hearing by app.previews.playing.collectAsStateWithLifecycle()
            MixSheet(
                sheet.model, hearing,
                onHear = { app.previews.hear(it, app.preferences.choices.value.options) },
                onStop = app.previews::stop,
                onUse = { voice ->
                    close()
                    app.scope.launch {
                        app.shelf.add(voice)
                        app.page.choose(voice)
                    }
                },
                onClose = close,
            )
        }
        Sheet.Speed -> SpeedSheet(page.speed, app.page::setSpeed, close)
        Sheet.SleepTimer -> {
            val sleep by app.sleep.state.collectAsStateWithLifecycle()
            SleepSheet(sleep, { app.sleep.set(it); close() }, close)
        }
        Sheet.Chapters -> ChaptersSheet(
            page.chapters, page.item?.chapter ?: 0, page.speed,
            onChoose = { app.page.openChapter(it); close() },
            onClose = close,
        )
        is Sheet.MobileData -> MobileDataSheet(
            sheet.downloads, app.downloads::size,
            onWait = { app.page.getAnyway(sheet.downloads, sheet.voice, false) },
            onUseMobile = { app.page.getAnyway(sheet.downloads, sheet.voice, true) },
            onClose = close,
        )
        is Sheet.NoSpace -> {
            val states by app.downloads.states.collectAsStateWithLifecycle()
            val context = LocalContext.current
            val smaller = Download.NANO.takeIf {
                it != sheet.download && states[it] != DownloadState.Ready && spaceNeeded(context, it) <= sheet.free
            }
            NoSpaceSheet(
                sheet.download, sheet.needed, sheet.free, smaller, app.downloads::size,
                onFree = { close(); showDownloads() },
                onSmaller = { close(); smaller?.let { app.page.get(it) } },
                onClose = close,
            )
        }
        is Sheet.Damaged -> {
            val download = sheet.model.download ?: return
            DamagedSheet(
                sheet.model, sheet.isMissing, app.downloads.size(download),
                onGet = { close(); app.page.get(download, page.voice) },
                onUseKitten = { close(); app.page.choose(DEFAULT_VOICE) },
                onClose = close,
            )
        }
        Sheet.OnlyLink -> OnlyLinkSheet(close)
        is Sheet.NoText, Sheet.LockedBook, is Sheet.Unreadable ->
            FileProblemSheet(sheet, onOpenAnother = { close(); openFile() }, onClose = close)
        is Sheet.DeleteDownload -> {
            val shelf by app.shelf.voices.collectAsStateWithLifecycle()
            val states by app.downloads.states.collectAsStateWithLifecycle()
            DeleteDownloadSheet(
                sheet.download, app.downloads.size(sheet.download), shelf.firstOrNull { it.isOwn }?.label?.takeIf { _ ->
                    val other = when (sheet.download) {
                        Download.CHATTERBOX -> Download.TURBO
                        Download.TURBO -> Download.CHATTERBOX
                        else -> null
                    }
                    other != null && states[other] != DownloadState.Ready
                },
                onDelete = {
                    close()
                    val isChosen = page.voice.model.download == sheet.download
                    delete(app, isChosen) { app.downloads.delete(sheet.download) }
                },
                onKeep = close,
            )
        }
        is Sheet.DeleteVoice -> DeleteVoiceSheet(
            sheet.voice,
            onDelete = {
                close()
                delete(app, page.voice.isSameAs(sheet.voice)) { app.shelf.delete(sheet.voice) }
            },
            onKeep = close,
        )
    }
}

private fun delete(app: Wiring, isChosen: Boolean, remove: suspend () -> Unit) {
    // First, so that the player does not open what is about to go.
    if (isChosen) {
        app.player.pause()
        app.page.choose(DEFAULT_VOICE)
    }
    app.scope.launch {
        app.engines.close()
        remove()
    }
}

@Composable
private fun Voices(app: Wiring, page: PageState, close: () -> Unit, addOwn: () -> Unit) {
    val shelf by app.shelf.voices.collectAsStateWithLifecycle()
    val states by app.downloads.states.collectAsStateWithLifecycle()
    val hearing by app.previews.playing.collectAsStateWithLifecycle()
    VoiceSheet(
        page.voice, shelf, states, app.downloads::size, ChatterboxTts.isSupported, hearing,
        VoiceActions(
            choose = { close(); app.page.choose(it) },
            hear = { app.previews.hear(it, app.preferences.choices.value.options) },
            stop = app.previews::stop,
            // Closed first: `get` may put the question about mobile data in its place.
            get = { download, voice -> close(); app.page.get(download, voice) },
            mix = { app.previews.stop(); app.page.show(Sheet.Mix(it)) },
            addOwn = { model -> close(); app.ownVoice.preferred = model; addOwn() },
            close = close,
        ),
    )
}

@Composable
private fun Saving(app: Wiring, page: PageState, state: SaveState, close: () -> Unit, showDownloads: () -> Unit) {
    val player by app.player.state.collectAsStateWithLifecycle()
    val choices by app.preferences.choices.collectAsStateWithLifecycle()
    val hearing by app.previews.playing.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val book = page.item?.takeIf { it.isBook }
    val name = if (book != null) {
        stringResource(R.string.save_chapter_name, book.title, book.chapter + 1)
    } else {
        suggestedName(page.text)
    }
    val done = {
        app.saver.dismiss()
        close()
    }
    SaveSheet(
        state, name, book?.let { it.chapter + 1 }, player.total, choices.m4a, choices.captions, hearing,
        SaveActions(
            save = { request ->
                app.previews.stop()
                app.preferences.change { it.copy(m4a = request.m4a, captions = request.captions) }
                app.saver.start(request, app.page.state.value.text)
            },
            cancel = app.saver::cancel,
            close = done,
            hear = { app.previews.hear(it, Uri.parse(it)) },
            stopHearing = app.previews::stop,
            share = { share(context, it) },
            freeSpace = { done(); showDownloads() },
        ),
    )
}

private fun share(context: Context, addresses: List<String>) {
    val uris = ArrayList(addresses.map(Uri::parse))
    val send = if (uris.size == 1) {
        Intent(Intent.ACTION_SEND).putExtra(Intent.EXTRA_STREAM, uris.first())
    } else {
        Intent(Intent.ACTION_SEND_MULTIPLE).putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
    }
    send.setType("audio/*").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    context.startActivity(Intent.createChooser(send, null))
}
