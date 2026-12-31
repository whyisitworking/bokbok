package com.example.bokbokdemo

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.log10

/** Records a voice into memory, and nowhere else: whoever has a recording can speak with that voice. */
class VoiceRecorder {
    /** Why there is no recording, for the user to read. */
    class Failure(message: String) : Exception(message)

    @Volatile private var isWanted = false

    /** Before [record]. From here on, [stop] counts. */
    fun prepare() {
        isWanted = true
    }

    /** Ends [record], which then returns what it has. */
    fun stop() {
        isWanted = false
    }

    /**
     * Records from [prepare] until [stop], or for [MAX_SECONDS]. The app needs the permission `RECORD_AUDIO`.
     *
     * @param onProgress Gets how many seconds there are, and how loud it is now, from 0 to 1. On a background thread.
     * @return Mono, -1 to 1, [SAMPLE_RATE] samples a second.
     */
    @SuppressLint("MissingPermission") // the screen has asked
    suspend fun record(onProgress: (seconds: Float, level: Float) -> Unit): FloatArray =
        withContext(Dispatchers.IO) {
            val recorder = try {
                AudioRecord.Builder()
                    // Every phone has this one, and leaves the sound as it is. `UNPROCESSED` is not on every phone, and
                    // the usual ones may filter noise and change the loudness, which changes the voice.
                    .setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
                    .setAudioFormat(format(AudioFormat.CHANNEL_IN_MONO))
                    .setBufferSizeInBytes(SAMPLE_RATE * Float.SIZE_BYTES) // a second, in case this thread has to wait
                    .build()
            } catch (_: UnsupportedOperationException) {
                throw Failure(NO_MICROPHONE)
            }
            try {
                recorder.startRecording()
                if (recorder.recordingState != AudioRecord.RECORDSTATE_RECORDING) throw Failure(NO_MICROPHONE)
                val samples = FloatArray(MAX_SECONDS * SAMPLE_RATE)
                var size = 0
                var heard = 0 // where the last sample is that is not zero
                while (isWanted && size < samples.size) {
                    ensureActive()
                    val block = minOf(BLOCK, samples.size - size)
                    val count = recorder.read(samples, size, block, AudioRecord.READ_BLOCKING)
                    if (count <= 0) throw Failure(NO_MICROPHONE)
                    var peak = 0f
                    for (i in size until size + count) {
                        if (samples[i] != 0f) heard = i
                        peak = maxOf(peak, abs(samples[i]))
                    }
                    size += count
                    // The system does not say that a call or the switch in the quick settings has taken the microphone.
                    // The app gets zeros then, which no real microphone gives for long.
                    if (size - heard > SAMPLE_RATE) throw Failure(NO_MICROPHONE)
                    // From -60 decibels up.
                    onProgress(size.toFloat() / SAMPLE_RATE, (1 + log10(maxOf(peak, 1e-3f)) / 3).coerceIn(0f, 1f))
                }
                samples.copyOf(size)
            } catch (_: IllegalStateException) {
                throw Failure(NO_MICROPHONE)
            } finally {
                recorder.release()
            }
        }

    companion object {
        const val SAMPLE_RATE = 48_000
        const val MAX_SECONDS = 30
        private const val BLOCK = SAMPLE_RATE / 20
        private const val NO_MICROPHONE =
            "The microphone gives no sound. A call or another app may be using it, or it is switched off. Try again."
    }
}

/** Plays a recording, and returns at its end. */
suspend fun play(recording: FloatArray) = withContext(Dispatchers.IO) {
    val track = AudioTrack.Builder()
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build()
        )
        .setAudioFormat(format(AudioFormat.CHANNEL_OUT_MONO))
        .build()
    try {
        track.play()
        var written = 0
        while (written < recording.size) {
            ensureActive()
            val size = minOf(VoiceRecorder.SAMPLE_RATE / 20, recording.size - written)
            val count = track.write(recording, written, size, AudioTrack.WRITE_BLOCKING)
            if (count <= 0) break
            written += count
        }
        delay(track.bufferSizeInFrames * 1000L / VoiceRecorder.SAMPLE_RATE) // until the rest has been heard
    } finally {
        track.release()
    }
}

private fun format(channels: Int) = AudioFormat.Builder()
    .setSampleRate(VoiceRecorder.SAMPLE_RATE)
    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
    .setChannelMask(channels)
    .build()
