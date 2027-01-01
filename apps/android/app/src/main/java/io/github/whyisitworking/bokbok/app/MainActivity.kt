package io.github.whyisitworking.bokbok.app

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import io.github.whyisitworking.bokbok.app.play.PlaybackLink
import io.github.whyisitworking.bokbok.app.ui.AppScreens
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull

private const val PAGE_MILLIS = 2_000L

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        lifecycle.addObserver(PlaybackLink(this))
        val app = parts as Wiring
        setContent { BokbokTheme { AppScreens(app) } }
        if (savedInstanceState == null) openEngine(app)
    }

    override fun onStop() {
        super.onStop()
        parts.page.store()
    }

    /** So that the first Play is quick. What goes wrong here is told by Play. */
    private fun openEngine(app: Wiring) {
        app.scope.launch {
            // A book has a voice of its own, which is known once it is on the page. An empty page has no item.
            withTimeoutOrNull(PAGE_MILLIS) { app.page.state.first { it.item != null } }
            val voice = app.page.state.value.voice
            launch(Dispatchers.Default) {
                runCatching { app.engines.get(voice, app.preferences.choices.value.options) }
            }
        }
    }
}
