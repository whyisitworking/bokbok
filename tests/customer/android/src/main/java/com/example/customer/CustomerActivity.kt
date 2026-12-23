package com.example.customer

import android.app.Activity
import android.media.AudioManager
import android.util.Log
import io.github.whyisitworking.kittenoxide.KittenModel
import io.github.whyisitworking.kittenoxide.KittenTts
import io.github.whyisitworking.kittenoxide.download.download
import io.github.whyisitworking.kittenoxide.download.isDownloaded
import io.github.whyisitworking.kittenoxide.fromAssets
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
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
        val model = KittenModel.PICO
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
        val audio = getSystemService(AudioManager::class.java)
        val volume = audio.getStreamVolume(AudioManager.STREAM_MUSIC)
        audio.setStreamVolume(AudioManager.STREAM_MUSIC, 0, 0)
        try {
            return KittenTts.open(this, files).use { use(it) }
        } finally {
            audio.setStreamVolume(AudioManager.STREAM_MUSIC, volume, 0)
        }
    }

    private suspend fun use(tts: KittenTts): String {
        var samples = 0
        val written = mutableListOf<String>()
        tts.stream(SENTENCE).collect { piece ->
            samples += piece.samples.size
            piece.words.forEach { written += SENTENCE.substring(it.source) }
        }
        val streamed = (samples.toDouble() / KittenTts.SAMPLE_RATE).seconds
        check(streamed > 1.seconds) { "stream gave only $streamed" }
        check(written == SENTENCE.split(" ")) { "stream gave the words $written" }

        val called = TimeSource.Monotonic.markNow()
        val heard = mutableListOf<String>()
        val spoken = tts.speak(SENTENCE) { heard += it.text }.audio
        val speaking = called.elapsedNow()
        check(heard == written) { "speak gave the words $heard" }
        check(spoken > 1.seconds && speaking >= spoken) { "speak took $speaking for $spoken of audio" }

        val untilStop = 3.seconds
        val stopping = runBlocking {
            val speech = async { tts.speak("$SENTENCE ".repeat(20)) }
            delay(untilStop)
            check(speech.isActive) { "the long text ended before stop" }
            val stopped = TimeSource.Monotonic.markNow()
            tts.stop()
            speech.await()
            stopped.elapsedNow()
        }
        check(stopping < 1.seconds) { "speak returned only $stopping after stop" }

        val licences = KittenTts.licences(this)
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
