package io.github.whyisitworking.bokbok

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.toList
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList

/** [ChatterboxTts] with the real [Engine], but a fake model and a fake output. The rest is as in [SpeakTest]. */
class ChatterboxSpeakTest {
    @get:Rule val folder = TemporaryFolder()

    @Test fun speaksWithWords() = test {
        val words = CopyOnWriteArrayList<String>()
        val result = chatterbox.speak(TEXT) { words += it.text }
        assertEquals(outputs.single().audio, result.audio)
        assertEquals(PIECES * FakeModel.PIECE, outputs.single().samples)
        assertEquals(ALL_WORDS, words)
        assertEquals(SpeechState.IDLE, chatterbox.state.value)
    }

    @Test fun streamsAndSaves() = test {
        val pieces = chatterbox.stream(TEXT, "TWO").toList()
        assertEquals(PIECES, pieces.size)
        val file = File(folder.root, "speech.wav")
        chatterbox.save(TEXT, file)
        assertEquals(44L + 2 * pieces.sumOf { it.samples.size }, file.length())
    }

    @Test fun stopsAndCloses() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { chatterbox.speak(SENTENCE) }
        output.finishing.await()
        chatterbox.stop()
        assertTrue(output.stopped)
        speech.await()
        model.holdAt(0)
        val file = File(folder.root, "stopped.wav")
        val saving = async { chatterbox.save(TEXT, file) }
        model.held.await()
        chatterbox.close()
        assertThrows<BokbokException.Closed> { saving.await() }
        assertFalse(file.exists())
        assertThrows<BokbokException.Closed> { chatterbox.speak(SENTENCE) }
    }

    @Test fun stopEndsSaving() = test {
        model.holdAt(1)
        val saving = async { chatterbox.save(TEXT, File(folder.root, "stopped.wav")) }
        model.held.await()
        chatterbox.stop()
        assertThrows<CancellationException> { saving.await() }
    }

    @Test fun pausesAndResumes() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { chatterbox.speak(SENTENCE) }
        output.finishing.await()
        chatterbox.pause()
        assertTrue(output.paused)
        assertEquals(SpeechState.PAUSED, chatterbox.state.first { it == SpeechState.PAUSED })
        assertTrue(chatterbox.resume())
        assertFalse(output.paused)
        output.releaseAll()
        speech.await()
    }

    @Test fun aNewerTextReplacesTheOlder() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val first = async { chatterbox.speak(TEXT) }
        output.finishing.await()
        chatterbox.speak(SENTENCE)
        assertThrows<BokbokException.Replaced> { first.await() }
        assertTrue(output.stopped)
    }

    /** The library knows no mixes for this model, and would say so only after the current speech has ended. */
    @Test fun aMixIsRefusedAndTheSpeechGoesOn() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { chatterbox.speak(SENTENCE) }
        output.finishing.await()
        for (voice in listOf("one+two", "one:70+two:30", "three")) {
            val error = assertThrows<BokbokException.UnknownVoice> { chatterbox.speak(TEXT, voice) }
            assertEquals("There is no voice “$voice”.", error.message)
        }
        assertFalse(output.stopped)
        output.releaseAll()
        assertEquals(output.audio, speech.await().audio)
    }

    @Test fun aGpuThatFailsOnTheWayLeavesItsReason() = test {
        model.gpuPieces = 0..1
        chatterbox.stream(TEXT).collect {
            val piece = model.computed.get() - 1
            assertEquals(if (piece < 2) Accelerator.GPU else Accelerator.CPU, chatterbox.accelerator)
            if (piece < 2) assertNull(chatterbox.acceleratorProblem) else assertEquals("lost", chatterbox.acceleratorProblem)
            if (piece == 1) model.acceleratorProblem = "lost"
        }
        assertEquals("lost", chatterbox.acceleratorProblem)
    }

    @Test fun whatWasPreparedForOtherFilesIsDeleted() {
        val model = folder.newFile("model.ktw").apply { writeText("one") }
        val root = File(folder.root, "prepared")
        val first = preparedFolder(root, model)
        assertFalse("nothing to delete yet", root.exists())
        first.mkdirs()
        File(first, "voice.prefix").writeText("x")
        assertEquals(first, preparedFolder(root, model))
        assertTrue(File(first, "voice.prefix").exists())
        model.writeText("another")
        val second = preparedFolder(root, model)
        assertFalse(second == first || first.exists())
    }

    @Test fun filesAndVoices() = test {
        assertEquals("chatterbox_nano", ChatterboxModel.NANO.fileName)
        assertEquals(listOf("original"), ChatterboxModel.NANO.voices.map { it.name })
        val files = ChatterboxModelFiles(File(folder.root, "chatterbox_nano")).files
        assertEquals(listOf("chatterbox_nano.ktw", "chatterbox_nano.cbv"), files.names)
        val missing = assertThrows<BokbokException.ModelMissing> { files.check() }
        assertEquals("chatterbox_nano.ktw", missing.file)
    }
}
