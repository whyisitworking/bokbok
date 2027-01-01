package io.github.whyisitworking.bokbok.app.voice

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.media.MediaPlayer
import android.net.Uri
import android.os.Handler
import android.os.Looper
import java.io.IOException
import kotlin.coroutines.resume
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext

private const val SAMPLE_TEXT = "This is how I sound when I read your text aloud."

/** @param beforeSound Pauses the player. */
class SoundPreviews(
    context: Context,
    private val scope: CoroutineScope,
    private val engines: Engines,
    private val beforeSound: () -> Unit,
) : Previews {
    private val context = context.applicationContext
    private val audio = context.getSystemService(AudioManager::class.java)
    private val attributes = AudioAttributes.Builder()
        .setUsage(AudioAttributes.USAGE_MEDIA)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build()
    private val key = MutableStateFlow<String?>(null)
    override val playing = key.asStateFlow()
    private var job: Job? = null
    private var turn = 0

    override fun hear(voice: Voice, options: EngineOptions) = start(voice.key) {
        if (voice.isMix || voice.isOwn) {
            val pieces = engines.get(voice, options).stream(SAMPLE_TEXT, voice, 1f).toList()
            val samples = FloatArray(pieces.sumOf { it.samples.size })
            var at = 0
            pieces.forEach { it.samples.copyInto(samples, at); at += it.samples.size }
            playSamples(samples, SAMPLE_RATE)
        } else {
            playFile {
                context.assets.openFd("samples/${voice.model.name}/${voice.name}.m4a").use { setDataSource(it) }
            }
        }
    }

    override fun hear(key: String, samples: FloatArray, sampleRate: Int) = start(key) {
        playSamples(samples, sampleRate)
    }

    override fun hear(key: String, audio: Uri) = start(key) { playFile { setDataSource(context, audio) } }

    override fun stop() {
        turn++
        job?.cancel()
        key.value = null
    }

    private fun start(name: String, sound: suspend () -> Unit) {
        beforeSound()
        stop()
        val mine = turn
        key.value = name
        job = scope.launch(Dispatchers.Main) {
            try {
                sound()
            } catch (_: EngineFault) {
                // The sample is just not heard.
            } finally {
                if (mine == turn) key.value = null
            }
        }
    }

    /** Holds the audio focus while [play] runs. Ends it if something else takes the focus or headphones are unplugged. */
    private suspend fun focused(play: suspend () -> Unit) = coroutineScope {
        val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
            .setAudioAttributes(attributes)
            .setOnAudioFocusChangeListener({ if (it < 0) cancel() }, Handler(Looper.getMainLooper()))
            .build()
        if (audio.requestAudioFocus(request) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) return@coroutineScope
        val scope = this
        val headphonesOut = object : BroadcastReceiver() {
            override fun onReceive(context: Context, intent: Intent) {
                if (intent.action == AudioManager.ACTION_AUDIO_BECOMING_NOISY) scope.cancel()
            }
        }
        context.registerReceiver(headphonesOut, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY))
        try {
            play()
        } finally {
            context.unregisterReceiver(headphonesOut)
            audio.abandonAudioFocusRequest(request)
        }
    }

    private suspend fun playFile(setSource: MediaPlayer.() -> Unit) = focused {
        val player = MediaPlayer()
        try {
            player.setAudioAttributes(attributes)
            player.setSource()
            suspendCancellableCoroutine { done ->
                player.setOnPreparedListener { it.start() }
                player.setOnCompletionListener { done.resume(Unit) }
                player.setOnErrorListener { _, _, _ -> done.resume(Unit); true }
                player.prepareAsync()
            }
        } catch (_: IOException) {
            // The file is gone.
        } catch (_: SecurityException) {
            // The app may no longer read the file.
        } finally {
            player.release()
        }
    }

    private suspend fun playSamples(samples: FloatArray, sampleRate: Int) = focused {
        withContext(Dispatchers.IO) {
            val format = AudioFormat.Builder()
                .setSampleRate(sampleRate)
                .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .build()
            val track = AudioTrack.Builder().setAudioAttributes(attributes).setAudioFormat(format).build()
            try {
                track.play()
                var written = 0
                while (written < samples.size) {
                    ensureActive()
                    val size = minOf(sampleRate / 20, samples.size - written)
                    val count = track.write(samples, written, size, AudioTrack.WRITE_BLOCKING)
                    if (count <= 0) break
                    written += count
                }
                track.stop() // also starts a sound that is shorter than the buffer
                delay(track.bufferSizeInFrames * 1000L / sampleRate) // until the rest has been heard
            } finally {
                track.release()
            }
        }
    }
}
