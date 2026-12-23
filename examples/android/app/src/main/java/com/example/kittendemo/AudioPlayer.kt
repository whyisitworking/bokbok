package com.example.kittendemo

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Plays speech as it arrives. */
class AudioPlayer(private val context: Context) {
    private val audio = context.getSystemService(AudioManager::class.java)
    private val attributes = AudioAttributes.Builder()
        .setUsage(AudioAttributes.USAGE_MEDIA)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build()

    /**
     * Returns when everything has been heard. Cancelling silences it at once, but only returns when [speech] has ended.
     * Calls [onInterrupted] on the main thread if something else needs the speaker, or the headphones come off.
     */
    suspend fun play(speech: Flow<FloatArray>, onInterrupted: () -> Unit) = withContext(Dispatchers.IO) {
        val track = newTrack()
        try {
            // Undispatched, so that it has begun, and will clean up, whatever happens next.
            val output = launch(start = CoroutineStart.UNDISPATCHED) { holdOutput(track, onInterrupted) }
            try {
                write(speech, track)
            } finally {
                withContext(NonCancellable) { output.cancelAndJoin() }
            }
        } finally {
            track.release()
        }
    }

    /** Has the speaker until cancelled. */
    private suspend fun holdOutput(track: AudioTrack, onInterrupted: () -> Unit) {
        val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
            .setAudioAttributes(attributes)
            .setOnAudioFocusChangeListener { change -> if (change < 0) onInterrupted() } // every kind of loss
            .build()
        val unplugged = object : BroadcastReceiver() {
            override fun onReceive(context: Context, intent: Intent) = onInterrupted()
        }
        check(audio.requestAudioFocus(focus) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) { "Another app is using the sound." }
        try {
            // Only the system can send this one, so the receiver needs no export flag.
            context.registerReceiver(unplugged, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY))
            track.play()
            awaitCancellation()
        } finally {
            track.pause()
            track.flush()
            context.unregisterReceiver(unplugged)
            audio.abandonAudioFocusRequest(focus)
        }
    }

    private suspend fun CoroutineScope.write(speech: Flow<FloatArray>, track: AudioTrack) {
        fun write(samples: FloatArray) {
            var at = 0
            while (at < samples.size) {
                ensureActive() // between short writes, so that a stop is noticed soon
                val count = track.write(samples, at, minOf(SLICE, samples.size - at), AudioTrack.WRITE_BLOCKING)
                check(count >= 0) { "The sound output failed ($count)." }
                at += count
            }
        }
        var written = 0
        speech.collect { samples ->
            write(samples)
            written += samples.size
        }
        // Silence pushes out what is still in the buffer. A text shorter than the buffer only starts playing now.
        val silence = FloatArray(SLICE)
        while (track.playbackHeadPosition < written) write(silence)
    }

    private fun newTrack() = AudioTrack.Builder()
        .setAudioAttributes(attributes)
        .setAudioFormat(
            AudioFormat.Builder()
                .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                .setSampleRate(KittenTts.SAMPLE_RATE)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .build()
        )
        .setBufferSizeInBytes(KittenTts.SAMPLE_RATE / 2 * Float.SIZE_BYTES) // half a second
        .build()

    private companion object {
        /** Samples in 50 ms. */
        const val SLICE = KittenTts.SAMPLE_RATE / 20
    }
}
