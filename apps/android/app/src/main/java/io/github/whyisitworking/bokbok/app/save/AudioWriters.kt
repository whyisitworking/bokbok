package io.github.whyisitworking.bokbok.app.save

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.ParcelFileDescriptor
import io.github.whyisitworking.bokbok.app.voice.SAMPLE_RATE
import java.io.Closeable
import java.io.FileOutputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder

interface AudioWriter : Closeable {
    fun write(samples: ShortArray, count: Int)
    /** Completes the file. Without it, the file is of no use. */
    fun finish()
}

private const val HEADER = 44

class WavWriter(file: ParcelFileDescriptor) : AudioWriter {
    private val stream = FileOutputStream(file.fileDescriptor)
    private val channel = stream.channel
    private var bytes = 0

    init {
        put(header())
    }

    override fun write(samples: ShortArray, count: Int) {
        val buffer = ByteBuffer.allocate(count * 2).order(ByteOrder.LITTLE_ENDIAN)
        buffer.asShortBuffer().put(samples, 0, count)
        put(buffer)
        bytes += count * 2
    }

    override fun finish() {
        channel.position(0)
        put(header())
    }

    override fun close() = stream.close()

    private fun put(buffer: ByteBuffer) {
        while (buffer.hasRemaining()) channel.write(buffer)
    }

    private fun header(): ByteBuffer = ByteBuffer.allocate(HEADER).order(ByteOrder.LITTLE_ENDIAN).apply {
        put("RIFF".toByteArray()).putInt(HEADER - 8 + bytes).put("WAVE".toByteArray())
        put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1) // PCM, one channel
        putInt(SAMPLE_RATE).putInt(SAMPLE_RATE * 2).putShort(2).putShort(16)
        put("data".toByteArray()).putInt(bytes)
        flip()
    }
}

private const val WAIT_US = 10_000L
private const val FRAME = 1024
/** How late AAC output begins, if the encoder does not say. */
private const val DELAY = 2112

class M4aWriter(file: ParcelFileDescriptor) : AudioWriter {
    private val muxer = MediaMuxer(file.fileDescriptor, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
    private val encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC).apply {
        val format = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, SAMPLE_RATE, 1)
        format.setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
        format.setInteger(MediaFormat.KEY_BIT_RATE, 96_000)
        configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        start()
    }
    private val info = MediaCodec.BufferInfo()
    private var track = -1
    private var samplesIn = 0L
    private var delay = DELAY
    private var frames = 0
    private var ended = false

    override fun write(samples: ShortArray, count: Int) {
        var from = 0
        while (from < count) {
            val index = encoder.dequeueInputBuffer(WAIT_US)
            if (index >= 0) {
                val buffer = encoder.getInputBuffer(index)!!.order(ByteOrder.nativeOrder())
                val size = minOf(count - from, buffer.capacity() / 2)
                buffer.asShortBuffer().put(samples, from, size)
                encoder.queueInputBuffer(index, 0, size * 2, time(), 0)
                samplesIn += size
                from += size
            }
            drain(0)
        }
    }

    override fun finish() {
        // The encoder drops what it still holds at the end, so silence pushes the last of the speech out.
        val silence = ShortArray(delay + FRAME)
        write(silence, silence.size)
        var index = encoder.dequeueInputBuffer(WAIT_US)
        while (index < 0) {
            drain(0)
            index = encoder.dequeueInputBuffer(WAIT_US)
        }
        encoder.queueInputBuffer(index, 0, 0, time(), MediaCodec.BUFFER_FLAG_END_OF_STREAM)
        while (!ended) drain(WAIT_US)
        muxing { muxer.stop() }
    }

    override fun close() {
        encoder.release()
        // After a failure, release() fails again, and would hide the first reason.
        runCatching { muxer.release() }
    }

    private fun time() = samplesIn * 1_000_000 / SAMPLE_RATE

    private fun drain(wait: Long) {
        while (!ended) {
            val index = encoder.dequeueOutputBuffer(info, wait)
            if (index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                val format = encoder.outputFormat
                if (format.containsKey(MediaFormat.KEY_ENCODER_DELAY)) delay = format.getInteger(MediaFormat.KEY_ENCODER_DELAY)
                muxing {
                    track = muxer.addTrack(format)
                    muxer.start()
                }
            } else if (index >= 0) {
                // The codec's settings are already in the track's format.
                if (info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0) {
                    val buffer = encoder.getOutputBuffer(index)!!
                    // So that captions stay in step, the frames of the delay are left out, not only moved in time: MediaMuxer
                    // spreads out equal times. One of them stays, because the decoder needs it for the first sound.
                    val leftOut = maxOf(delay / FRAME - 1, 0)
                    if (frames++ >= leftOut) {
                        info.presentationTimeUs -= leftOut * FRAME * 1_000_000L / SAMPLE_RATE
                        muxing { muxer.writeSampleData(track, buffer, info) }
                    }
                }
                ended = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                encoder.releaseOutputBuffer(index, false)
            } else {
                return
            }
        }
    }

    /** MediaMuxer reports a full phone as an [IllegalStateException]. */
    private fun muxing(block: () -> Unit) {
        try {
            block()
        } catch (e: IllegalStateException) {
            throw IOException(e)
        }
    }
}
