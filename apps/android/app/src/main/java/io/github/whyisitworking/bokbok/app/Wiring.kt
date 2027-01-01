package io.github.whyisitworking.bokbok.app

import android.content.Context
import io.github.whyisitworking.bokbok.app.books.AndroidFileReader
import io.github.whyisitworking.bokbok.app.data.StoredLibrary
import io.github.whyisitworking.bokbok.app.data.StoredPreferences
import io.github.whyisitworking.bokbok.app.data.StoredShelf
import io.github.whyisitworking.bokbok.app.data.openDatabase
import io.github.whyisitworking.bokbok.app.downloads.LibraryDownloads
import io.github.whyisitworking.bokbok.app.page.AppPageModel
import io.github.whyisitworking.bokbok.app.page.PageModel
import io.github.whyisitworking.bokbok.app.page.Sheet
import io.github.whyisitworking.bokbok.app.play.AndroidSoundRights
import io.github.whyisitworking.bokbok.app.play.NowPlaying
import io.github.whyisitworking.bokbok.app.play.Phase
import io.github.whyisitworking.bokbok.app.play.SleepClock
import io.github.whyisitworking.bokbok.app.play.StoredSpeechPlayer
import io.github.whyisitworking.bokbok.app.play.TrackOutput
import io.github.whyisitworking.bokbok.app.save.SaveState
import io.github.whyisitworking.bokbok.app.save.appSaver
import io.github.whyisitworking.bokbok.app.voice.AndroidMicrophone
import io.github.whyisitworking.bokbok.app.voice.LibraryEngines
import io.github.whyisitworking.bokbok.app.voice.OwnVoiceMaker
import io.github.whyisitworking.bokbok.app.voice.SoundPreviews
import io.github.whyisitworking.bokbok.app.voice.SpeechEngine
import io.github.whyisitworking.bokbok.app.voice.makeOwnVoice
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class Wiring(context: Context) : AppParts {
    private val app = context.applicationContext
    private val database = openDatabase(app)

    override val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    override val library = StoredLibrary(app, database)
    override val shelf = StoredShelf(app, database, scope)
    override val preferences = StoredPreferences(app, scope)
    override val engines = LibraryEngines(app, shelf.folder)
    override val previews = SoundPreviews(app, scope, engines) { player.pause() }
    override val player = StoredSpeechPlayer(
        scope, Dispatchers.Default.limitedParallelism(1), engines, TrackOutput(), AndroidSoundRights(app),
        File(app.cacheDir, "sound"), ::noteGpu,
    )
    override val sleep = SleepClock(scope, player)
    override val downloads = LibraryDownloads(app, scope)
    override val saver = appSaver(app, player)

    /** A text or a file has come to the page: the screens go back to it. */
    val arrived = MutableStateFlow(false)

    private val pageModel = AppPageModel(
        scope, library, shelf, preferences, player, sleep, downloads, AndroidFileReader(app),
        app.getString(R.string.sample_text),
    )
    override val page: PageModel = object : PageModel by pageModel {
        override fun openText(text: String, playsAtOnce: Boolean) {
            closeSaved()
            pageModel.openText(text, playsAtOnce)
            arrived.value = true
        }

        override fun openFile(file: File, name: String) {
            closeSaved()
            pageModel.openFile(file, name)
            arrived.value = true
        }
    }

    /** "Saved", or why it was not, must not lie over what comes next. A save that runs stays. */
    private fun closeSaved() {
        if (saver.state.value == SaveState.None || saver.state.value is SaveState.Making) return
        // The saved file may be playing, and its button goes with the sheet.
        previews.stop()
        saver.dismiss()
        if (pageModel.state.value.sheet == Sheet.Save) pageModel.show(null)
    }

    override val nowPlaying = page.state.map { state ->
        val item = state.item
        when {
            item == null -> NowPlaying(app.getString(R.string.app_name), state.voice.label)
            item.isBook ->
                NowPlaying(item.title, app.getString(R.string.chapter_line, item.chapter + 1, state.voice.label))
            else -> NowPlaying(item.title, state.voice.label)
        }
    }.stateIn(scope, SharingStarted.Eagerly, NowPlaying(app.getString(R.string.app_name), ""))

    /** Lives here, so that a turned phone does not lose the recording. */
    val ownVoice = OwnVoiceMaker(
        scope, AndroidMicrophone(), downloads, shelf,
        { samples, name, file -> makeOwnVoice(app, engines, samples, name, file) },
    )

    /** The text that was last heard, for a report. */
    var playedText: String? = null
        private set

    init {
        // Before an activity can copy something in.
        File(app.cacheDir, "incoming").deleteRecursively()
        scope.launch { library.forgetRemoved() }
        scope.launch {
            player.state.collect { if (it.phase == Phase.PLAYING) playedText = page.state.value.text }
        }
    }

    /** The switch for the graphics chip is hidden only on a phone where it never worked. */
    private fun noteGpu(engine: SpeechEngine) {
        val works = engine.usesGpu
        val refused = engine.gpuRefused
        preferences.change {
            val seen = it.gpuSeen || works
            it.copy(gpuSeen = seen, gpuRefused = it.gpuRefused || (refused && !seen))
        }
    }
}
