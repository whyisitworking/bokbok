package io.github.whyisitworking.bokbok.app

import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.download
import io.github.whyisitworking.bokbok.app.downloads.megabytes
import io.github.whyisitworking.bokbok.app.play.Phase
import io.github.whyisitworking.bokbok.app.play.PlaybackLink
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.voice.DEFAULT_VOICE
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import io.github.whyisitworking.bokbok.app.voice.builtInVoices
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.DurationUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch

/** The beginning of "Alice's Adventures in Wonderland", which is in the public domain. */
private val ALICE = """
Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it, "and what is the use of a book," thought Alice "without pictures or conversations?"

So she was considering in her own mind (as well as she could, for the hot day made her feel very sleepy and stupid), whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies, when suddenly a White Rabbit with pink eyes ran close by her.

There was nothing so very remarkable in that; nor did Alice think it so very much out of the way to hear the Rabbit say to itself, "Oh dear! Oh dear! I shall be late!" (when she thought it over afterwards, it occurred to her that she ought to have wondered at this, but at the time it all seemed quite natural); but when the Rabbit actually took a watch out of its waistcoat-pocket, and looked at it, and then hurried on, Alice started to her feet, for it flashed across her mind that she had never before seen a rabbit with either a waistcoat-pocket, or a watch to take out of it, and burning with curiosity, she ran across the field after it, and fortunately was just in time to see it pop down a large rabbit-hole under the hedge.

In another moment down went Alice after it, never once considering how in the world she was to get out again.

The rabbit-hole went straight on like a tunnel for some way, and then dipped suddenly down, so suddenly that Alice had not a moment to think about stopping herself before she found herself falling down a very deep well.

Either the well was very deep, or she fell very slowly, for she had plenty of time as she went down to look about her and to wonder what was going to happen next. First, she tried to look down and make out what she was coming to, but it was too dark to see anything.
""".trim().take(2_000)

private fun oneHour() = (1..31).joinToString("\n\n") { "Chapter $it.\n\n$ALICE" }.take(60_000)

/** Lives as long as the app, so that the log goes on with the screen locked or the activity gone. */
private object SoundCheck {
    var text by mutableStateOf("Hello there. This is the sound check of Bokbok.")
    var voice by mutableStateOf(DEFAULT_VOICE)
    private var opened: String? = null
    private var log: Job? = null

    fun play(parts: AppParts) {
        val isNew = opened != text
        if (isNew) {
            parts.player.open(text, voice, 1f)
            opened = text
        }
        start(parts, if (isNew) Duration.ZERO else parts.player.state.value.played)
        parts.player.play()
    }

    fun choose(parts: AppParts, chosen: Voice) {
        voice = chosen
        if (opened != null) parts.player.setVoice(chosen)
    }

    private fun start(parts: AppParts, from: Duration) {
        log?.cancel()
        val since = SystemClock.elapsedRealtime()
        var hasSounded = false
        var waits = 0
        fun line() {
            val state = parts.player.state.value
            val passed = (SystemClock.elapsedRealtime() - since).milliseconds
            Log.i(
                "SoundCheck",
                "since Play ${passed.inSeconds()} s, heard ${(state.played - from).inSeconds()} s, " +
                    "phase ${state.phase}, getting ready after first sound $waits times" +
                    (state.cause?.let { ", cause $it" } ?: ""),
            )
        }
        log = parts.scope.launch(Dispatchers.Default) {
            launch {
                while (true) {
                    delay(60_000)
                    line()
                }
            }
            parts.player.state.map { it.phase }.distinctUntilChanged().collect {
                if (it == Phase.PLAYING) hasSounded = true
                if (it == Phase.GETTING_READY && hasSounded) waits++
                line()
            }
        }
    }
}

private fun Duration.inSeconds() = "%.1f".format(toDouble(DurationUnit.SECONDS))

/** A plain screen to hear the player before the real page exists. Its words are not in strings.xml: it is never released. */
class SoundCheckActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        lifecycle.addObserver(PlaybackLink(this))
        setContent { BokbokTheme { Surface(Modifier.fillMaxSize()) { Screen(parts) } } }
    }
}

@Composable
private fun Screen(parts: AppParts) {
    val state by parts.player.state.collectAsStateWithLifecycle()
    val downloads by parts.downloads.states.collectAsStateWithLifecycle()
    val shelf by parts.shelf.voices.collectAsStateWithLifecycle()
    val fault by parts.player.faults.collectAsStateWithLifecycle(null)
    val onPhone = Model.entries.filter { model -> model.download.let { it == null || downloads[it] == DownloadState.Ready } }
    val voices = onPhone.flatMap(::builtInVoices) + shelf.filter { it.model in onPhone }

    Column(
        Modifier.safeDrawingPadding().verticalScroll(rememberScrollState()).padding(Space.l),
        verticalArrangement = Arrangement.spacedBy(Space.s),
    ) {
        OutlinedTextField(SoundCheck.text, { SoundCheck.text = it }, Modifier.fillMaxWidth(), maxLines = 5)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(Space.s)) {
            Button({ SoundCheck.play(parts) }) { Text("Play") }
            Button({ parts.player.pause() }) { Text("Pause") }
            Button({ parts.player.jumpBy(-10) }) { Text("-10") }
            Button({ parts.player.jumpBy(10) }) { Text("+10") }
            Button({ SoundCheck.text = oneHour() }) { Text("One hour") }
            for (wanted in listOf(Download.KOKORO, Download.CHATTERBOX)) {
                val size = megabytes(parts.downloads.size(wanted))
                // On Wi-Fi only.
                Button({ parts.downloads.start(wanted, mobileToo = false) }) { Text("Get ${wanted.title} ($size MB)") }
            }
        }
        Text(
            "${state.phase}, sentence ${state.sentence}, ${state.played.inSeconds()} of ${state.total.inSeconds()} s" +
                (state.cause?.let { ", cause $it" } ?: "") + (fault?.let { ", fault $it" } ?: ""),
        )
        for (wanted in listOf(Download.KOKORO, Download.CHATTERBOX)) Text("${wanted.title}: ${downloads[wanted]}")
        for (voice in voices) {
            Row(
                Modifier.fillMaxWidth().heightIn(min = Size.target).clickable { SoundCheck.choose(parts, voice) },
                verticalAlignment = Alignment.CenterVertically,
            ) {
                RadioButton(voice.key == SoundCheck.voice.key, onClick = null)
                Text(voice.title, Modifier.padding(start = Space.s))
            }
        }
    }
}
