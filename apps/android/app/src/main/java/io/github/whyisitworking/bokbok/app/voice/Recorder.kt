package io.github.whyisitworking.bokbok.app.voice

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

const val RECORDING_RATE = 48_000
const val MAX_RECORDING_SECONDS = 30
private const val BLOCK = RECORDING_RATE / 20

/** Records into memory only: whoever has a recording can speak with that voice. */
interface Microphone {
    /** Until [stop], at most 30 seconds. 48 kHz, one channel, -1 to 1. Null if there was no sound. */
    suspend fun record(onSeconds: (Float) -> Unit): FloatArray?
    fun stop()
}

class AndroidMicrophone : Microphone {
    @Volatile private var isWanted = false

    override suspend fun record(onSeconds: (Float) -> Unit): FloatArray? {
        isWanted = true // before the first suspension, so that a quick stop counts
        return read(onSeconds)
    }

    override fun stop() {
        isWanted = false
    }

    @SuppressLint("MissingPermission") // the screen asks before it records
    private suspend fun read(onSeconds: (Float) -> Unit): FloatArray? = withContext(Dispatchers.IO) {
        val recorder = try {
            AudioRecord.Builder()
                // Leaves the sound as it is on every phone. Others may filter and change the voice.
                .setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setSampleRate(RECORDING_RATE)
                        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                        .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                        .build(),
                )
                .setBufferSizeInBytes(RECORDING_RATE * Float.SIZE_BYTES) // a second, in case this thread has to wait
                .build()
        } catch (_: UnsupportedOperationException) {
            return@withContext null
        }
        try {
            recorder.startRecording()
            if (recorder.recordingState != AudioRecord.RECORDSTATE_RECORDING) return@withContext null
            val samples = FloatArray(MAX_RECORDING_SECONDS * RECORDING_RATE)
            var size = 0
            var heard = -1 // where the last sample is that is not zero
            while (isWanted && size < samples.size) {
                ensureActive()
                val count = recorder.read(samples, size, minOf(BLOCK, samples.size - size), AudioRecord.READ_BLOCKING)
                if (count <= 0) return@withContext null
                for (i in size until size + count) if (samples[i] != 0f) heard = i
                size += count
                // A call or the microphone switch gives zeros, which a real microphone does not for a whole second.
                if (size - heard > RECORDING_RATE) return@withContext null
                onSeconds(size.toFloat() / RECORDING_RATE)
            }
            if (size > 0 && heard < 0) null else samples.copyOf(size)
        } catch (_: IllegalStateException) {
            null
        } finally {
            recorder.release()
        }
    }
}
