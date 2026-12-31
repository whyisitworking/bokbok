package io.github.whyisitworking.bokbok

import android.content.Context
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.flow.toList
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import kotlin.math.abs

/** Chatterbox Nano from its real files. */
class ChatterboxTest {
    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext
    private val files = ChatterboxModelFiles(File("/data/local/tmp/bokbok-models", ChatterboxModel.NANO.fileName))

    @Before fun needsTheProcessor() = assumeTrue("ARMv8.2", ChatterboxTts.isSupported)

    @Test fun speaksWithWords() = test {
        ChatterboxTts.open(context, files, accelerator = Accelerator.CPU).use { tts ->
            assertEquals(ChatterboxModel.NANO.voices.map { it.name }, tts.voices)
            assertNull(tts.acceleratorProblem)
            val pieces = tts.stream("Hello there.").toList()
            assertEquals(listOf("Hello", "there."), pieces.flatMap { it.words }.map { it.text })
            assertEquals(listOf(0..4, 6..11), pieces.flatMap { it.words }.map { it.source })
            val samples = pieces.sumOf { it.samples.size }
            assertTrue("$samples", samples > BokbokTts.SAMPLE_RATE / 4)
            assertTrue(pieces.maxOf { piece -> piece.samples.maxOf(::abs) } > 0.05f)
            val wav = File(context.cacheDir, "chatterbox.wav")
            tts.save("Hello there.", wav)
            assertEquals(44L + 2 * samples, wav.length())
            assertTrue(tts.stream(" \n ").toList().isEmpty())
        }
        val prepared = File(context.noBackupFilesDir, "bokbok-chatterbox-voices").walk().filter { it.isFile }.toList()
        assertEquals("$prepared", 1, prepared.size)
    }

    @Test fun theWatermarkCanBeSwitchedOff() = test {
        val (marked, plain) = listOf(true, false).map { on ->
            ChatterboxTts.open(context, files, accelerator = Accelerator.CPU, watermark = on).use { tts ->
                tts.stream("Hello there.").toList().single()
            }
        }
        assertEquals(marked.samples.size, plain.samples.size)
        assertFalse(marked.samples.contentEquals(plain.samples))
        val (markedWords, plainWords) = listOf(marked, plain).map { piece ->
            piece.words.map { listOf(it.text, it.source, it.start, it.end) }
        }
        assertEquals(markedWords, plainWords)
    }

    /** Whichever it is, there is a reason if it is not the one that was asked for. */
    @Test fun speaksOnTheGpuOrSaysWhyNot() = test {
        var hasGpu = false
        ChatterboxTts.open(context, files, Accelerator.GPU, cpuFallback = true).use { tts ->
            Log.i("BokbokTest", "Chatterbox Nano: ${tts.accelerator}, problem: ${tts.acceleratorProblem}")
            assertEquals(tts.accelerator == Accelerator.GPU, tts.acceleratorProblem == null)
            assertTrue(tts.stream("Hello there.").toList().isNotEmpty())
            hasGpu = tts.accelerator == Accelerator.GPU
        }
        // Without the fallback, nobody else decides.
        val strict = runCatching { ChatterboxTts.open(context, files, Accelerator.GPU).close() }.exceptionOrNull()
        if (hasGpu) assertNull(strict) else assertTrue("$strict", strict is BokbokException.AcceleratorFailed)
    }

    @Test fun badFiles() = test {
        val folder = File(context.cacheDir, "bad-chatterbox").apply { deleteRecursively(); mkdirs() }
        try {
            val bad = ChatterboxModelFiles(File(folder, "chatterbox_nano"))
            val missing = assertThrows<BokbokException.ModelMissing> { ChatterboxTts.open(context, bad, Accelerator.CPU) }
            assertEquals("chatterbox_nano.ktw", missing.file)
            File(folder, "chatterbox_nano.cbv").writeBytes(File("${files.path}.cbv").readBytes())
            RandomAccessFile("${files.path}.ktw", "r").use { file ->
                File(folder, "chatterbox_nano.ktw").writeBytes(ByteArray(1 shl 20).also { file.readFully(it) })
            }
            val damaged = assertThrows<BokbokException.ModelDamaged> { ChatterboxTts.open(context, bad, Accelerator.CPU) }
            assertTrue("${damaged.message}", "chatterbox_nano.ktw" in damaged.message!!)
        } finally {
            folder.deleteRecursively()
        }
    }
}
