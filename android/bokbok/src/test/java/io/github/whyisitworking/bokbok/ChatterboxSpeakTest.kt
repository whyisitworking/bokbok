package io.github.whyisitworking.bokbok

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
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

    @Test fun everyTextHasItsOwnSettings() = test {
        val sampling = ChatterboxSampling(temperature = 0.5f, topP = 1f, topK = 3, repetitionPenalty = 1f)
        chatterbox.speak(SENTENCE, "TWO", sampling, seed = -7)
        chatterbox.save(SENTENCE, File(folder.root, "speech.wav"), sampling = sampling, seed = 8)
        chatterbox.stream(SENTENCE, sampling = sampling, seed = 9).toList()
        chatterbox.speak(SENTENCE)
        assertEquals(listOf("two", null, null, null), model.starts.map { it.first })
        assertEquals(listOf(-7L, 8L, 9L, 0L), model.starts.map { it.second.seed })
        assertEquals(List(3) { sampling }, model.starts.map { it.second.sampling }.take(3))
        with(model.starts.last().second.sampling) {
            assertEquals(listOf(0.8f, 0.95f, 1000, 1.2f), listOf(temperature, topP, topK, repetitionPenalty))
        }
    }

    @Test fun impossibleSettingsAreRefused() = test {
        for (number in listOf(0f, 0.009f, 100.1f, -1f, Float.NaN, Float.POSITIVE_INFINITY)) {
            assertThrows<IllegalArgumentException> { ChatterboxSampling(temperature = number) }
            assertThrows<IllegalArgumentException> { ChatterboxSampling(repetitionPenalty = number) }
        }
        for (number in listOf(0f, -0.1f, 1.001f, Float.NaN)) {
            assertThrows<IllegalArgumentException> { ChatterboxSampling(topP = number) }
        }
        assertThrows<IllegalArgumentException> { ChatterboxSampling(topK = 0) }
        ChatterboxSampling(0.01f, 1f, 1, 100f)
        ChatterboxSampling(100f, Float.MIN_VALUE, Int.MAX_VALUE, 0.01f)
    }

    @Test fun voicesComeAndGo() = test {
        chatterbox.addVoice(File("Me"))
        assertEquals(listOf("one", "two", "Me"), chatterbox.voices)
        chatterbox.speak(SENTENCE, "me")
        assertEquals("Me", model.starts.last().first)
        assertThrows<BokbokException.Engine> { chatterbox.addVoice(File("damaged")) }
        assertThrows<BokbokException.Engine> { chatterbox.removeVoice("one") }
        assertThrows<BokbokException.UnknownVoice> { chatterbox.removeVoice("you") }
        assertEquals(listOf("one", "two", "Me"), chatterbox.voices)
        chatterbox.removeVoice("ME")
        assertEquals(VOICES, chatterbox.voices)
        assertThrows<BokbokException.UnknownVoice> { chatterbox.speak(SENTENCE, "me") }
        chatterbox.close()
        assertThrows<BokbokException.Closed> { chatterbox.addVoice(File("Me")) }
        assertThrows<BokbokException.Closed> { chatterbox.removeVoice("Me") }
    }

    /** The library ignores the case of A to Z only. */
    @Test fun namesThatDifferInAnAccentedCapital() = test {
        chatterbox.addVoice(File("Élise"))
        chatterbox.addVoice(File("élise"))
        chatterbox.speak(SENTENCE, "élise")
        assertEquals("élise", model.starts.last().first)

        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { chatterbox.speak(SENTENCE, "Élise") }
        output.finishing.await()
        chatterbox.removeVoice("élise")
        assertFalse(output.stopped)
        output.releaseAll()
        speech.await()
    }

    @Test fun changingTheVoiceThatSpeaksEndsItLikeStop() = test {
        for (change in listOf<suspend () -> Unit>({ chatterbox.addVoice(File("ME")) }, { chatterbox.removeVoice("me") })) {
            chatterbox.addVoice(File("me"))
            val output = prepare(FakeOutput(holdsFinish = true))
            val speech = async { chatterbox.speak(SENTENCE, "me") }
            output.finishing.await()
            change()
            assertTrue(output.stopped)
            speech.await()
            assertEquals(SpeechState.IDLE, chatterbox.state.value)
        }
    }

    /** The library would say that the text is over, and the file would look complete. */
    @Test fun aFileIsNotCutShortWhenItsVoiceGoes() = test {
        chatterbox.addVoice(File("me"))
        model.holdAt(1)
        val file = File(folder.root, "speech.wav")
        val saving = async { chatterbox.save(TEXT, file, "me") }
        model.held.await()
        val removing = async(start = CoroutineStart.UNDISPATCHED) { chatterbox.removeVoice("me") }
        model.release()
        removing.await()
        assertThrows<CancellationException> { saving.await() }
        assertFalse(file.exists())
    }

    @Test fun otherSpeechGoesOnWhenVoicesChange() = test {
        chatterbox.addVoice(File("me"))
        for (voice in listOf(null, "me")) {
            val output = prepare(FakeOutput(holdsFinish = true))
            val speech = async { chatterbox.speak(TEXT, voice) }
            output.finishing.await()
            chatterbox.addVoice(File("other"))
            chatterbox.removeVoice("other")
            assertFalse(output.stopped)
            output.releaseAll()
            assertEquals(output.audio, speech.await().audio)
        }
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
        assertEquals("chatterbox_turbo", ChatterboxModel.TURBO.fileName)
        assertEquals(listOf("original"), ChatterboxModel.TURBO.voices.map { it.name })
        val files = ChatterboxModelFiles(File(folder.root, "chatterbox_nano")).files
        assertEquals(listOf("chatterbox_nano.ktw", "chatterbox_nano.cbv"), files.names)
        val missing = assertThrows<BokbokException.ModelMissing> { files.check() }
        assertEquals("chatterbox_nano.ktw", missing.file)
    }
}
