package io.github.whyisitworking.bokbok

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.toList
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.TimeSource

/** `save` with the real [Engine], but a fake model. */
class SaveTest {
    @get:Rule val folder = TemporaryFolder()

    private val target by lazy { File(folder.root, "speech.wav") }

    @Before fun anOldFile() = target.writeText("old")

    @Test fun writesEveryPiece() = test {
        model.sample = 1f
        model.gpuPieces = 0..<PIECES
        val result = tts.save(TEXT, target)
        val file = target.readBytes()
        assertArrayEquals(WavFile.header(2L * PIECES * FakeModel.PIECE), file.copyOf(44))
        val samples = List(PIECES * FakeModel.PIECE) { listOf(0xff.toByte(), 0x7f.toByte()) }.flatten()
        assertEquals(samples, file.drop(44))
        assertOnlyTheTarget()

        assertEquals(100.milliseconds * PIECES, result.audio)
        assertTrue(result.computing > Duration.ZERO)
        assertTrue(result.firstAudio > Duration.ZERO)
        assertEquals(Accelerator.GPU, result.accelerator)
        assertTrue(outputs.isEmpty()) // it plays nothing
    }

    @Test fun nothingToSay() = test {
        val result = tts.save("", target)
        assertEquals(SpeechResult(Duration.ZERO, Duration.ZERO, Duration.ZERO, Accelerator.CPU), result)
        assertArrayEquals(WavFile.header(0), target.readBytes())
    }

    @Test fun stopThrowsCancellation() = whileSaving { saving ->
        tts.stop()
        assertThrows<CancellationException> { saving.await() }
    }

    /**
     * As when an app calls both one right after the other, on the main thread. On a busy machine, the file can be ready
     * first.
     */
    @Test fun stopRightAfterTheCall() = test {
        repeat(200) {
            val saving = async(start = CoroutineStart.UNDISPATCHED) { tts.save(TEXT, target) }
            tts.stop()
            assertEndedOrReady<CancellationException>(saving)
        }
    }

    @Test fun newerSpeechRightAfterTheCall() = test {
        repeat(200) {
            val saving = async(start = CoroutineStart.UNDISPATCHED) { tts.save(TEXT, target) }
            val speech = async(start = CoroutineStart.UNDISPATCHED) { tts.speak(SENTENCE) }
            assertEndedOrReady<BokbokException.Replaced>(saving)
            assertTrue(speech.await().audio > Duration.ZERO)
        }
    }

    /** At once, and while it writes a piece. */
    @Test fun stopAndThenCloseThrowsCancellation() {
        whileSaving { saving ->
            tts.stop()
            tts.close()
            assertThrows<CancellationException> { saving.await() }
        }
        repeat(100) { i ->
            test {
                val saving = async(start = CoroutineStart.UNDISPATCHED) { runCatching { tts.save(TEXT, target) } }
                waitFor(10.microseconds * i)
                tts.stop()
                tts.close()
                val result = saving.await()
                assertTrue("$result", result.isSuccess || result.exceptionOrNull() is CancellationException)
            }
            target.writeText("old")
        }
    }

    @Test fun cancelThrowsCancellation() = whileSaving { saving ->
        saving.cancel()
        assertThrows<CancellationException> { saving.await() }
    }

    @Test fun closeThrowsClosed() = whileSaving { saving ->
        tts.close()
        assertThrows<BokbokException.Closed> { saving.await() }
    }

    @Test fun newerTextReplacesIt() = whileSaving { saving ->
        val newer = async { tts.stream(SENTENCE).toList() }
        assertThrows<BokbokException.Replaced> { saving.await() }
        model.release()
        assertEquals(1, newer.await().size)
    }

    @Test fun engineFailure() = test {
        model.failAt = 2
        assertThrows<BokbokException.Engine> { tts.save(TEXT, target) }
        assertUnchanged()
    }

    /** At any moment, also while it writes: either all is there, or nothing has changed. */
    @Test fun stopNeverLeavesAPart() = test {
        repeat(300) { i ->
            target.writeText("old")
            val saving = async { runCatching { tts.save(TEXT, target) } }
            waitFor(10.microseconds * i)
            tts.stop()
            val result = saving.await()
            if (result.isSuccess) {
                assertEquals(44L + 2 * PIECES * FakeModel.PIECE, target.length())
                assertOnlyTheTarget()
            } else {
                assertTrue("$result", result.exceptionOrNull() is CancellationException)
                assertUnchanged()
            }
        }
    }

    /** As above, but the caller has to learn that the file is there. */
    @Test fun cancelNeverLeavesAPart() = test {
        repeat(300) { i ->
            target.writeText("old")
            var result: Result<SpeechResult>? = null
            val saving = async { result = runCatching { tts.save(TEXT, target) } }
            waitFor(10.microseconds * i)
            saving.cancel()
            saving.join()
            if (result?.isSuccess == true) {
                assertEquals(44L + 2 * PIECES * FakeModel.PIECE, target.length())
                assertOnlyTheTarget()
            } else {
                assertUnchanged()
            }
        }
    }

    @Test fun replacesASpeech() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { tts.speak(SENTENCE) }
        output.finishing.await()
        tts.save(SENTENCE, target)
        assertThrows<BokbokException.Replaced> { speech.await() }
        assertTrue(output.stopped)
    }

    @Test fun badInputDoesNotEndTheCurrentSpeech() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { tts.speak(SENTENCE) }
        output.finishing.await()
        assertThrows<BokbokException.UnknownVoice> { tts.save(SENTENCE, target, voice = "nobody") }
        assertThrows<BokbokException.SpeedOutOfRange> { tts.save(SENTENCE, target, speed = 5f) }
        assertUnchanged()
        assertFalse(output.stopped)
        output.releaseAll()
        speech.await()
    }

    @Test fun fileErrors() = test {
        val noFolder = File(folder.root, "none/speech.wav")
        val aFolder = folder.newFolder("folder.wav")
        for (wrong in listOf(noFolder, aFolder)) {
            val error = assertThrows<BokbokException.Storage> { tts.save(SENTENCE, wrong) }
            assertTrue(error.message!!, error.message!!.startsWith("A file could not be written or deleted: "))
        }
        assertEquals(0, model.computed.get()) // at once, and not at the end
        assertTrue(aFolder.isDirectory)
        aFolder.delete()
        assertUnchanged()
        tts.save(SENTENCE, target) // the engine is free again
    }

    // Helpers

    /** `delay` is too coarse: saving takes a few milliseconds. */
    private fun waitFor(time: Duration) {
        val start = TimeSource.Monotonic.markNow()
        while (start.elapsedNow() < time) Thread.onSpinWait()
    }

    /** [end] is called while the second piece is computed, which does not finish by itself. */
    private fun whileSaving(end: suspend Setup.(Deferred<SpeechResult>) -> Unit) = test {
        model.holdAt(1)
        val saving = async { tts.save(TEXT, target) }
        model.held.await()
        assertEquals("old", target.readText())
        assertTrue(folder.root.list()!!.single { it != target.name }.startsWith("."))
        end(saving)
        saving.join()
        assertUnchanged()
    }

    private suspend inline fun <reified E : Throwable> assertEndedOrReady(saving: Deferred<SpeechResult>) {
        saving.join()
        if (saving.getCompletionExceptionOrNull() == null) target.writeText("old") else assertThrows<E> { saving.await() }
        assertUnchanged()
    }

    private fun assertUnchanged() {
        assertEquals("old", target.readText())
        assertOnlyTheTarget()
    }

    private fun assertOnlyTheTarget() = assertEquals(listOf(target.name), folder.root.list()!!.toList())
}
