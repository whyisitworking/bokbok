package io.github.whyisitworking.bokbok.app

import android.app.Application
import android.content.Context
import io.github.whyisitworking.bokbok.app.data.Library
import io.github.whyisitworking.bokbok.app.data.Preferences
import io.github.whyisitworking.bokbok.app.data.VoiceShelf
import io.github.whyisitworking.bokbok.app.downloads.Downloads
import io.github.whyisitworking.bokbok.app.page.PageModel
import io.github.whyisitworking.bokbok.app.play.NowPlaying
import io.github.whyisitworking.bokbok.app.play.SleepTimer
import io.github.whyisitworking.bokbok.app.play.SpeechPlayer
import io.github.whyisitworking.bokbok.app.save.Saver
import io.github.whyisitworking.bokbok.app.voice.Engines
import io.github.whyisitworking.bokbok.app.voice.Previews
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.StateFlow

/** Everything that lives as long as the app. Made in Wiring.kt. */
interface AppParts {
    val scope: CoroutineScope
    val library: Library
    val shelf: VoiceShelf
    val preferences: Preferences
    val engines: Engines
    val previews: Previews
    val player: SpeechPlayer
    val nowPlaying: StateFlow<NowPlaying>
    val sleep: SleepTimer
    val downloads: Downloads
    val saver: Saver
    val page: PageModel
}

class BokbokApp : Application() {
    lateinit var parts: AppParts

    override fun onCreate() {
        super.onCreate()
        parts = Wiring(this)
    }
}

val Context.parts: AppParts get() = (applicationContext as BokbokApp).parts
