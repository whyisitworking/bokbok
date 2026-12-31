package com.example.customer

import android.app.Activity
import android.media.AudioManager
import android.util.Log
import io.github.whyisitworking.bokbok.Accelerator
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.ChatterboxModel
import io.github.whyisitworking.bokbok.ChatterboxTts
import io.github.whyisitworking.bokbok.SpeechPiece
import io.github.whyisitworking.bokbok.SpeechResult
import io.github.whyisitworking.bokbok.SpokenWord
import io.github.whyisitworking.bokbok.download.download
import io.github.whyisitworking.bokbok.download.isDownloaded
import io.github.whyisitworking.bokbok.fromAssets
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.runBlocking
import java.io.IOException
import java.net.URL
import kotlin.concurrent.thread
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/** The smallest app that speaks, but silently: it writes to the log what it did. run.sh starts it, and reads that. */
class CustomerActivity : Activity() {
    // Not earlier: only an app that can be seen gets the audio focus.
    override fun onResume() {
        super.onResume()
        if (started) return
        started = true
        val run = intent.getStringExtra("run")
        val mode = intent.getStringExtra("mode")
        thread {
            val result = try {
                "ok: " + runBlocking { speak(mode) }
            } catch (e: Throwable) {
                "error: $e"
            }
            Log.i("Customer", "$run $result")
        }
    }

    private suspend fun speak(mode: String?): String {
        if (mode?.startsWith("chatterbox") == true) return speakWithChatterbox(mode)
        val model = BokbokModel.PICO
        val files = when (mode) {
            "online" -> {
                check(!model.isDownloaded(this)) { "the model is already there, so this would not test the download" }
                model.download(this)
            }
            "offline" -> {
                check(!hasNetwork()) { "there is a network, so this would prove nothing" }
                check(model.isDownloaded(this)) { "the model is not there" }
                model.download(this)
            }
            "assets" -> model.fromAssets(this)
            else -> error("unknown mode $mode")
        }
        return silently {
            BokbokTts.open(this, files).use { tts ->
                use(tts::stream, { text, onWord -> tts.speak(text, onWord = onWord) }, tts::stop)
            }
        }
    }

    /** From the server of run.sh, or without a network. */
    private suspend fun speakWithChatterbox(mode: String): String {
        val model = ChatterboxModel.NANO
        val isOnline = mode == "chatterbox-online"
        check(isOnline || !hasNetwork()) { "there is a network, so this would prove nothing" }
        check(model.isDownloaded(this) != isOnline) { "the model should be there only for the second run" }
        val files = if (isOnline) model.download(this, intent.getStringExtra("source")!!) else model.download(this)
        return silently {
            ChatterboxTts.open(this, files, Accelerator.GPU, cpuFallback = true).use { tts ->
                val made = use({ tts.stream(it) }, { text, onWord -> tts.speak(text, onWord = onWord) }, tts::stop)
                "$made, on the ${tts.accelerator} (${tts.acceleratorProblem})"
            }
        }
    }

    private suspend fun silently(speak: suspend () -> String): String {
        val audio = getSystemService(AudioManager::class.java)
        val volume = audio.getStreamVolume(AudioManager.STREAM_MUSIC)
        audio.setStreamVolume(AudioManager.STREAM_MUSIC, 0, 0)
        try {
            return speak()
        } finally {
            audio.setStreamVolume(AudioManager.STREAM_MUSIC, volume, 0)
        }
    }

    /** With the functions that both engines have. */
    private suspend fun use(
        stream: (String) -> Flow<SpeechPiece>, speak: suspend (String, ((SpokenWord) -> Unit)?) -> SpeechResult,
        stop: () -> Unit,
    ): String {
        var samples = 0
        val written = mutableListOf<String>()
        stream(SENTENCE).collect { piece ->
            samples += piece.samples.size
            piece.words.forEach { written += SENTENCE.substring(it.source) }
        }
        val streamed = (samples.toDouble() / BokbokTts.SAMPLE_RATE).seconds
        check(streamed > 1.seconds) { "stream gave only $streamed" }
        check(written == SENTENCE.split(" ")) { "stream gave the words $written" }

        val called = TimeSource.Monotonic.markNow()
        val heard = mutableListOf<String>()
        val spoken = speak(SENTENCE) { heard += it.text }.audio
        val speaking = called.elapsedNow()
        check(heard == written) { "speak gave the words $heard" }
        check(spoken > 1.seconds && speaking >= spoken) { "speak took $speaking for $spoken of audio" }

        val untilStop = 3.seconds
        val stopping = runBlocking {
            val speech = async { speak("$SENTENCE ".repeat(20), null) }
            delay(untilStop)
            check(speech.isActive) { "the long text ended before stop" }
            val stopped = TimeSource.Monotonic.markNow()
            stop()
            speech.await()
            stopped.elapsedNow()
        }
        check(stopping < 1.seconds) { "speak returned only $stopping after stop" }

        val licences = BokbokTts.licences(this)
        check("Apache License" in licences && "libunwind" in licences) { "the licences are not complete" }

        return "streamed $streamed, spoke $spoken and ${heard.size} words in $speaking, returned $stopping after stop, " +
            "licences of ${licences.length} characters"
    }

    private fun hasNetwork() = try {
        URL("https://huggingface.co").openStream().close()
        true
    } catch (_: IOException) {
        false
    }

    private companion object {
        /** Of the process, because the system may create the activity again. run.sh ends the process between two runs. */
        var started = false

        const val SENTENCE = "Hello from an app that has only the release files."
    }
}
