package io.github.whyisitworking.kittenoxide

import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.util.UUID
import kotlin.math.abs
import kotlin.math.floor

/**
 * Writes a WAV file piece by piece, with the same bytes as `audio::wav` in rust/src/audio.rs: mono, 16 bits.
 *
 * Until [moveToTarget], all goes to a temporary file in the same folder, which [close] deletes. All functions block,
 * and throw an [IOException] if something goes wrong.
 */
internal class WavFile(
    private val target: File, private val maxSize: Long = MAX_SIZE,
    open: (File) -> RandomAccessFile = { RandomAccessFile(it, "rw") },
) : AutoCloseable {
    private val temporary = File(target.absoluteFile.parentFile, ".kitten-oxide-${UUID.randomUUID()}.part")
    private val output: RandomAccessFile

    /** Of the samples, in bytes. */
    private var size = 0L

    init {
        if (target.isDirectory) throw IOException("$target is a folder.")
        output = open(temporary)
        try {
            output.write(header(0))
        } catch (e: IOException) {
            close()
            throw e
        }
    }

    fun write(samples: FloatArray) {
        val bytes = ByteBuffer.allocate(BYTES_PER_SAMPLE * samples.size).order(ByteOrder.LITTLE_ENDIAN)
        if (size + bytes.capacity() > maxSize) throw IOException("A WAV file cannot hold more than 4 GB.")
        for (sample in samples) bytes.putShort(pcm(sample))
        output.write(bytes.array())
        size += bytes.capacity()
    }

    /** Fills in the sizes. After that, the file is complete. */
    fun finish() {
        output.seek(0)
        output.write(header(size))
        // Otherwise the new name could survive a power failure, and the contents not.
        output.fd.sync()
        output.close()
    }

    /** Replaces the target, if there is one. */
    fun moveToTarget() {
        Files.move(temporary.toPath(), target.toPath(), ATOMIC_MOVE)
    }

    override fun close() {
        try {
            output.close()
        } finally {
            temporary.delete() // it is not there any more if all went well
        }
    }

    companion object {
        private const val BYTES_PER_SAMPLE = 2

        /** The format counts bytes in 32 bits, and 36 of the header's count too. Enough for 24 hours. */
        const val MAX_SIZE = 0xffff_ffffL - 36

        /** For samples of [size] bytes. */
        fun header(size: Long): ByteArray = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray())
            putInt((36 + size).toInt())
            put("WAVEfmt ".toByteArray())
            putInt(16)
            putShort(1) // PCM
            putShort(1) // channels
            putInt(KittenTts.SAMPLE_RATE)
            putInt(KittenTts.SAMPLE_RATE * BYTES_PER_SAMPLE)
            putShort(BYTES_PER_SAMPLE.toShort())
            putShort(16) // bits per sample
            put("data".toByteArray())
            putInt(size.toInt())
        }.array()

        /** As Rust rounds and converts: halves go away from zero, what is too large to the limit, and NaN to zero. */
        private fun pcm(sample: Float): Short {
            val scaled = (sample * 32767f).toDouble()
            val rounded = if (scaled < 0) -floor(abs(scaled) + 0.5) else floor(scaled + 0.5)
            return rounded.toInt().coerceIn(-32768, 32767).toShort()
        }
    }
}
