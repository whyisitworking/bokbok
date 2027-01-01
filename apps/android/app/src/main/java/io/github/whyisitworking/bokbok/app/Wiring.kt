package io.github.whyisitworking.bokbok.app

import android.content.Context
import io.github.whyisitworking.bokbok.app.data.StoredLibrary
import io.github.whyisitworking.bokbok.app.data.StoredPreferences
import io.github.whyisitworking.bokbok.app.data.StoredShelf
import io.github.whyisitworking.bokbok.app.data.openDatabase
import io.github.whyisitworking.bokbok.app.downloads.LibraryDownloads
import io.github.whyisitworking.bokbok.app.page.PageModel
import io.github.whyisitworking.bokbok.app.play.AndroidSoundRights
import io.github.whyisitworking.bokbok.app.play.NowPlaying
import io.github.whyisitworking.bokbok.app.play.SleepClock
import io.github.whyisitworking.bokbok.app.play.StoredSpeechPlayer
import io.github.whyisitworking.bokbok.app.play.TrackOutput
import io.github.whyisitworking.bokbok.app.save.Saver
import io.github.whyisitworking.bokbok.app.voice.LibraryEngines
import io.github.whyisitworking.bokbok.app.voice.SoundPreviews
import io.github.whyisitworking.bokbok.app.voice.SpeechEngine
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow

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
    override val nowPlaying = MutableStateFlow(NowPlaying(app.getString(R.string.app_name), ""))
    override val sleep = SleepClock(scope, player)
    override val downloads = LibraryDownloads(app, scope)
    override val saver: Saver get() = error("Task 21 adds it")
    override val page: PageModel get() = error("Task 21 adds it")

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
