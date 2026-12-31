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
    private val cloning = ChatterboxCloningFiles(File("/data/local/tmp/bokbok-models/chatterbox_nano_clone.ktw"))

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

    @Test fun settingsChangeTheSpeech() = test {
        ChatterboxTts.open(context, files, accelerator = Accelerator.CPU).use { tts ->
            suspend fun speech(sampling: ChatterboxSampling = ChatterboxSampling(), seed: Long = 0) =
                tts.stream("Hello there.", null, sampling, seed).toList().single().samples
            val usual = speech()
            assertFalse(usual.contentEquals(speech(seed = 1)))
            assertFalse(usual.contentEquals(speech(ChatterboxSampling(topK = 1))))
            assertTrue("back to the defaults", usual.contentEquals(speech()))
        }
    }

    /** From a recording that the model's own voice speaks. */
    @Test fun clonesAVoice() = test {
        val folder = File(context.cacheDir, "voices").apply { deleteRecursively(); mkdirs() }
        try {
            ChatterboxTts.open(context, files, accelerator = Accelerator.CPU).use { tts ->
                val text = "The rain had stopped by noon. Nobody in the village had expected that, least of all the old " +
                    "fisherman. He put down his cup, looked at the sky for a long time, and smiled."
                val pieces = tts.stream(text).toList()
                val recording = FloatArray(pieces.sumOf { it.samples.size })
                pieces.fold(0) { at, piece -> piece.samples.copyInto(recording, at); at + piece.samples.size }
                assertTrue("${recording.size}", recording.size > 5 * BokbokTts.SAMPLE_RATE)

                val voice = File(folder, "me.cbv")
                cloning.makeVoice(recording, BokbokTts.SAMPLE_RATE, "Me", voice)
                assertEquals(listOf("me.cbv"), folder.list()!!.toList())
                tts.addVoice(voice)
                voice.delete() // not needed any more
                assertEquals(listOf("original", "Me"), tts.voices)
                val speech = tts.stream("Hello there.", "me").toList()
                assertEquals(listOf("Hello", "there."), speech.flatMap { it.words }.map { it.text })
                assertTrue(speech.maxOf { piece -> piece.samples.maxOf(::abs) } > 0.05f)
                val prepared = File(context.noBackupFilesDir, "bokbok-chatterbox-voices")
                fun preparedVoices() = prepared.walk().count { it.isFile }
                val before = preparedVoices()
                tts.removeVoice("me")
                assertEquals(before - 1, preparedVoices())
                assertEquals(listOf("original"), tts.voices)
                assertThrows<BokbokException.UnknownVoice> { tts.speak("Hello there.", "Me") }

                cloning.makeVoice(recording, BokbokTts.SAMPLE_RATE, "original", voice)
                val taken = assertThrows<BokbokException.Engine> { tts.addVoice(voice) }
                assertTrue("${taken.message}", "original" in taken.message!!)
            }
        } finally {
            folder.deleteRecursively()
        }
    }

    @Test fun whatNoVoiceCanBeMadeOf() = test {
        val folder = File(context.cacheDir, "no-voices").apply { deleteRecursively(); mkdirs() }
        try {
            val voice = File(folder, "me.cbv")
            val noise = FloatArray(6 * 16_000) { ((it * 7919) % 2000 - 1000) / 10_000f }
            val short = assertThrows<BokbokException.Recording> {
                cloning.makeVoice(noise.copyOf(3 * 16_000), 16_000, "me", voice)
            }
            assertTrue("${short.message}", "3.0 seconds" in short.message!!)
            assertThrows<BokbokException.Recording> { cloning.makeVoice(FloatArray(6 * 16_000), 16_000, "me", voice) }
            assertThrows<BokbokException.Engine> { cloning.makeVoice(noise, 16_000, "", voice) }
            assertThrows<BokbokException.Storage> { cloning.makeVoice(noise, 16_000, "me", File(folder, "none/me.cbv")) }
            val missing = ChatterboxCloningFiles(File(folder, "chatterbox_nano_clone.ktw"))
            assertThrows<BokbokException.ModelMissing> { missing.makeVoice(noise, 16_000, "me", voice) }
            missing.path.writeText("something else")
            assertThrows<BokbokException.ModelDamaged> { missing.makeVoice(noise, 16_000, "me", voice) }
            assertEquals(listOf("chatterbox_nano_clone.ktw"), folder.list()!!.toList())
        } finally {
            folder.deleteRecursively()
        }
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
