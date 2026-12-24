package io.github.whyisitworking.kittenoxide

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import kotlin.math.nextDown
import kotlin.math.nextUp

class WavFileTest {
    @get:Rule val folder = TemporaryFolder()

    private val target by lazy { File(folder.root, "speech.wav") }

    /** By hand, from the rules of `audio::wav` in rust/src/audio.rs. */
    @Test fun sameBytesAsRust() {
        write(
            floatArrayOf(0f, 1f, -1f, 0.5f, -0.5f, 0.25f), // the halves are at 16383.5, which goes away from zero
            floatArrayOf(1.5f, -1.5f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN),
        )
        val expected = bytes(
            0x52, 0x49, 0x46, 0x46, 58, 0, 0, 0, 0x57, 0x41, 0x56, 0x45, // RIFF, 36 + 22, WAVE
            0x66, 0x6d, 0x74, 0x20, 16, 0, 0, 0, 1, 0, 1, 0, // fmt, its size, PCM, one channel
            0xc0, 0x5d, 0, 0, 0x80, 0xbb, 0, 0, 2, 0, 16, 0, // 24000 per second, 48000 bytes, 2 each, 16 bits
            0x64, 0x61, 0x74, 0x61, 22, 0, 0, 0, // data, its size
            0, 0, 0xff, 0x7f, 0x01, 0x80, 0, 0x40, 0, 0xc0, 0, 0x20,
            0xff, 0x7f, 0, 0x80, 0xff, 0x7f, 0, 0x80, 0, 0,
        )
        assertArrayEquals(expected, target.readBytes())
    }

    @Test fun roundsLikeRust() {
        val half = 1.5259254723787308e-5f // times 32767, it is 0.5
        write(floatArrayOf(half, half.nextDown(), -half, (-half).nextUp()))
        assertArrayEquals(bytes(1, 0, 0, 0, 0xff, 0xff, 0, 0), target.readBytes().drop(44).toByteArray())
    }

    @Test fun withoutSamples() {
        write()
        val file = target.readBytes()
        assertEquals(44, file.size)
        assertArrayEquals(bytes(36, 0, 0, 0), file.copyOfRange(4, 8))
        assertArrayEquals(bytes(0, 0, 0, 0), file.copyOfRange(40, 44))
    }

    @Test fun appearsOnlyWhenComplete() {
        target.writeText("old")
        WavFile(target).use { wav ->
            wav.write(FloatArray(10))
            wav.finish()
            assertEquals("old", target.readText())
            assertEquals(2, folder.root.list()!!.size) // in the same folder, so that it can replace the target
            wav.moveToTarget()
        }
        assertEquals(64, target.length())
        assertEquals(listOf(target), folder.root.listFiles()!!.toList())
    }

    @Test fun leavesNothingBehind() {
        target.writeText("old")
        WavFile(target).use { it.write(FloatArray(10)) }
        assertEquals("old", target.readText())
        assertEquals(listOf(target), folder.root.listFiles()!!.toList())
    }

    /** As when the disk is full from the beginning. */
    @Test fun leavesNothingBehindIfItCannotBegin() {
        var isClosed = false
        assertThrows(IOException::class.java) {
            WavFile(target, open = { file ->
                object : RandomAccessFile(file, "rw") {
                    override fun write(bytes: ByteArray) = throw IOException("full")

                    override fun close() {
                        isClosed = true
                        super.close()
                    }
                }
            })
        }
        assertTrue(isClosed)
        assertEquals(emptyList<File>(), folder.root.listFiles()!!.toList())
    }

    @Test fun moreThanTheFormatCanHold() {
        // With the 36 bytes of the header that count too, just within 32 bits.
        assertEquals(0xffff_ffffL - 36, WavFile.MAX_SIZE)
        WavFile(target, maxSize = 21).use { wav ->
            wav.write(FloatArray(10))
            val error = assertThrows(IOException::class.java) { wav.write(FloatArray(1)) }
            assertTrue(error.message!!, "4 GB" in error.message!!)
        }
        assertEquals(emptyList<File>(), folder.root.listFiles()!!.toList())
    }

    /** The sizes have no sign. */
    @Test fun headerOfAVeryLargeFile() {
        val header = WavFile.header(0xffff_fff0L - 36)
        assertArrayEquals(bytes(0xf0, 0xff, 0xff, 0xff), header.copyOfRange(4, 8))
        assertArrayEquals(bytes(0xcc, 0xff, 0xff, 0xff), header.copyOfRange(40, 44))
    }

    private fun write(vararg pieces: FloatArray) = WavFile(target).use { wav ->
        pieces.forEach(wav::write)
        wav.finish()
        wav.moveToTarget()
    }

    private fun bytes(vararg values: Int) = ByteArray(values.size) { values[it].toByte() }
}
