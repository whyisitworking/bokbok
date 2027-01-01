package io.github.whyisitworking.bokbok.app.play

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTimestamp
import android.media.AudioTrack
import android.os.Build
import kotlinx.coroutines.delay

private const val RATE = 24_000

/** What the sound is, for the track and for the audio focus. */
internal val speechAttributes: AudioAttributes = AudioAttributes.Builder()
    .setUsage(AudioAttributes.USAGE_MEDIA)
    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
    .build()

class TrackOutput : SoundOutput {
    private var track = newTrack()
    private var playing = false
    private var volume = 1f
    private var written = 0L
    /** Samples counted as heard because the track that had them died. */
    private var base = 0L
    private var last = 0L
    private var flushes = 0
    /** A timestamp older than this belongs to before the last flush or play. */
    private var since = System.nanoTime()
    private val stamp = AudioTimestamp()

    override val heard: Long
        @Synchronized get() {
            var position = track.playbackHeadPosition.toLong() and 0xffffffffL
            if (track.getTimestamp(stamp) && stamp.nanoTime >= since) {
                val now = stamp.framePosition + ((System.nanoTime() - stamp.nanoTime) * RATE / 1e9).toLong()
                position = minOf(position, now)
            }
            last = maxOf(last, minOf(base + position, written))
            return last
        }

    override suspend fun write(samples: ShortArray, count: Int) {
        val flush = synchronized(this) { flushes }
        var from = 0
        while (true) {
            val wait = synchronized(this) {
                // A flush meanwhile throws these samples away too.
                if (flush != flushes) return
                val done = track.write(samples, from, count - from, AudioTrack.WRITE_NON_BLOCKING)
                if (done < 0) {
                    replace()
                } else {
                    from += done
                    written += done
                }
                if (playing) 10L else 100L
            }
            if (from >= count) return
            delay(wait)
        }
    }

    @Synchronized
    override fun play() {
        repair()
        playing = true
        since = System.nanoTime()
        track.play()
    }

    @Synchronized
    override fun pause() {
        playing = false
        track.pause()
    }

    @Synchronized
    override fun flush() {
        repair()
        track.pause()
        track.flush()
        written = 0
        base = 0
        last = 0
        flushes++
        since = System.nanoTime()
        if (playing) track.play()
    }

    @Synchronized
    override fun setVolume(volume: Float) {
        this.volume = volume
        track.setVolume(volume)
    }

    /** A [replace] that could not open the loudspeaker left a released track behind. */
    private fun repair() {
        if (track.state != AudioTrack.STATE_INITIALIZED) replace()
    }

    private fun replace() {
        track.release()
        track = newTrack()
        track.setVolume(volume)
        base = written
        since = System.nanoTime()
        if (playing) track.play()
    }

    private fun newTrack(): AudioTrack {
        val format = AudioFormat.Builder()
            .setSampleRate(RATE)
            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .build()
        val least = AudioTrack.getMinBufferSize(RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val track = AudioTrack.Builder()
            .setAudioAttributes(speechAttributes)
            .setAudioFormat(format)
            .setTransferMode(AudioTrack.MODE_STREAM)
            // Half a second of 16-bit samples is as many bytes as there are samples in a second.
            .setBufferSizeInBytes(maxOf(RATE, least))
            .build()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) track.setStartThresholdInFrames(1200)
        return track
    }
}
