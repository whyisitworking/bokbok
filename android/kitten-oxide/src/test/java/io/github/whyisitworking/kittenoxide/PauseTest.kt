package io.github.whyisitworking.kittenoxide

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.random.Random
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.nanoseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/** `pause`, `resume` and `state` with the real [Engine], but a fake model and a fake output. */
class PauseTest {
    private val allWords = List(2 * PIECES) { "word $it" }

    @Test fun pauseWaitsAndResumeGoesOn() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        assertEquals(SpeechState.IDLE, tts.state.value)
        val speech = async(start = CoroutineStart.UNDISPATCHED) { tts.speak(TEXT) }
        assertEquals(SpeechState.SPEAKING, tts.state.value) // as soon as it is called
        output.finishing.await()

        tts.pause()
        assertTrue(output.paused)
        assertEquals(SpeechState.PAUSED, tts.state.value)
        delay(50.milliseconds)
        assertFalse(speech.isCompleted)
        assertFalse(output.stopped)

        assertTrue(tts.resume())
        assertFalse(output.paused)
        assertEquals(SpeechState.SPEAKING, tts.state.value)
        output.releaseAll()
        assertEquals(output.audio, speech.await().audio)
        assertEquals(SpeechState.IDLE, tts.state.value)
        assertEquals(listOf("start", "pause", "resume"), output.log)
    }

    @Test fun nothingToPauseOrToResume() = test {
        tts.pause()
        assertFalse(tts.resume())
        assertEquals(SpeechState.IDLE, tts.state.value)

        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { tts.speak(SENTENCE) }
        output.finishing.await()
        assertFalse(tts.resume()) // it is not paused
        assertEquals(SpeechState.SPEAKING, tts.state.value)
        tts.pause()
        tts.pause()
        assertTrue(tts.resume()) // once is enough
        assertFalse(tts.resume())
        output.releaseAll()
        speech.await()
        tts.pause()
        assertFalse(tts.resume())
        assertEquals(SpeechState.IDLE, tts.state.value)
        assertTrue(tts.speak(SENTENCE).audio > Duration.ZERO)
    }

    @Test fun streamAndSaveAreNotPaused() = test {
        val states = watchStates()
        assertEquals(PIECES, tts.stream(TEXT).countPieces { tts.pause() })
        val file = Files.createTempFile("speech", ".wav").toFile()
        try {
            model.holdAt(1)
            val saving = async { tts.save(TEXT, file) }
            model.held.await()
            tts.pause()
            assertFalse(tts.resume())
            model.release()
            assertTrue(saving.await().audio > Duration.ZERO)
        } finally {
            file.delete()
        }
        assertEquals(listOf(SpeechState.IDLE), states)
    }

    @Test fun streamEndsAPausedSpeech() = test {
        val speech = paused(FakeOutput(holdsFinish = true))
        assertEquals(1, tts.stream(SENTENCE).toList().size)
        assertThrows<KittenException.Replaced> { speech.await() }
        assertEquals(SpeechState.IDLE, tts.state.value)
    }

    @Test fun pauseWhileComputingTheFirstPiece() = test {
        val output = prepare(FakeOutput())
        model.holdAt(0)
        val speech = async { tts.speak(TEXT) }
        model.held.await()
        tts.pause()
        assertEquals(SpeechState.PAUSED, tts.state.value)
        model.release()
        output.finishing.await()
        assertEquals("pause", output.log[0])
        assertEquals("start paused", output.log[1])
        assertTrue(output.paused)
        delay(50.milliseconds)
        assertFalse(speech.isCompleted)
        assertTrue(tts.resume())
        assertEquals(100.milliseconds * PIECES, speech.await().audio)
    }

    @Test fun pauseAndResumeBeforeTheFirstPiece() = test {
        val output = prepare(FakeOutput())
        model.holdAt(0)
        val speech = async { tts.speak(TEXT) }
        model.held.await()
        tts.pause()
        assertTrue(tts.resume())
        model.release()
        speech.await()
        assertEquals(listOf("pause", "resume", "start"), output.log)
    }

    @Test fun refusedResumeCanBeTriedAgain() = test {
        val output = FakeOutput(holdsFinish = true)
        val speech = paused(output)
        output.refuses = true
        repeat(2) {
            assertFalse(tts.resume())
            assertEquals(SpeechState.PAUSED, tts.state.value)
            assertTrue(output.paused)
        }
        output.refuses = false
        assertTrue(tts.resume())
        output.releaseAll()
        speech.await()
    }

    /** What nothing can repair is an error, for either behaviour. */
    @Test fun outputThatCannotGoOn() {
        for (behaviour in InterruptionBehavior.entries) test(behaviour) {
            val output = FakeOutput(holdsFinish = true)
            val speech = paused(output)
            output.resumeError = IllegalStateException("no speaker")
            assertFalse(tts.resume())
            val error = assertThrows<KittenException.AudioOutput> { speech.await() }
            assertTrue(error.message!!, "no speaker" in error.message!!)
            assertTrue(output.stopped)
            assertEquals(SpeechState.IDLE, tts.state.value)
            assertTrue(tts.speak(SENTENCE).audio > Duration.ZERO)
        }
    }

    @Test fun outputThatFailsAgain() {
        for (behaviour in InterruptionBehavior.entries) test(behaviour) {
            val output = FakeOutput(holdsFinish = true)
            val speech = paused(output)
            assertTrue(tts.resume())
            output.interrupt(IllegalStateException("no speaker"))
            val error = assertThrows<KittenException.AudioOutput> { speech.await() }
            assertTrue(error.message!!, "no speaker" in error.message!!)
            assertEquals(SpeechState.IDLE, tts.state.value)
        }
    }

    // Endings

    @Test fun endingsOfAPausedSpeech() {
        val endings = listOf<suspend Setup.(Deferred<SpeechResult>) -> Unit>(
            { speech -> tts.stop(); assertTrue(speech.await().audio > Duration.ZERO) },
            { speech -> speech.cancel(); assertThrows<CancellationException> { speech.await() } },
            { speech -> tts.close(); assertThrows<KittenException.Closed> { speech.await() } },
            { speech ->
                model.release()
                assertTrue(tts.speak(SENTENCE).audio > Duration.ZERO)
                assertThrows<KittenException.Replaced> { speech.await() }
            },
        )
        for (end in endings) for (moment in 0..2) test {
            // While it computes, while the output is full, and at the end of the sound.
            val output = prepare(FakeOutput(consumes = moment != 1, holdsFinish = true, heard = 0))
            if (moment == 0) model.holdAt(1)
            val words = CopyOnWriteArrayList<String>()
            val speech = async { tts.speak(TEXT) { words += it.text } }
            listOf(model.held, output.full, output.finishing)[moment].await()
            tts.pause()
            withTimeout(5.seconds) { end(speech) }
            assertTrue(output.stopped)
            assertEquals(SpeechState.IDLE, tts.state.value)
            assertFalse(tts.resume())
            assertEquals(emptyList<String>(), words)
        }
    }

    @Test fun newerTextIsNotPaused() = test {
        val old = paused(FakeOutput(holdsFinish = true))
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { tts.speak(SENTENCE) }
        assertThrows<KittenException.Replaced> { old.await() }
        output.finishing.await()
        assertFalse(output.paused)
        assertEquals(SpeechState.SPEAKING, tts.state.value)
        output.releaseAll()
        speech.await()
    }

    /** The state is the same before and after, so watching it would not wake the old one. */
    @Test fun pausedSpeechAfterAPausedSpeech() = test {
        repeat(100) {
            val old = prepare(FakeOutput(holdsFinish = true, heard = 0))
            val first = async { tts.speak(TEXT) { } }
            old.finishing.await()
            tts.pause()
            val new = prepare(FakeOutput(holdsFinish = true))
            val second = async(start = CoroutineStart.UNDISPATCHED) { tts.speak(SENTENCE) }
            tts.pause()
            assertThrows<KittenException.Replaced> { first.await() }
            assertEquals(SpeechState.PAUSED, tts.state.value)
            assertTrue(tts.resume())
            new.releaseAll()
            second.await()
        }
    }

    // Interruptions

    @Test fun interruptionPauses() = test(InterruptionBehavior.PAUSE) {
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { tts.speak(TEXT) }
        output.finishing.await()
        output.interrupt()
        assertTrue(output.paused)
        tts.state.first { it == SpeechState.PAUSED }
        output.interrupt() // late news
        delay(50.milliseconds)
        assertFalse(speech.isCompleted)
        assertTrue(tts.resume())
        output.releaseAll()
        speech.await()
    }

    @Test fun interruptionStopsByDefault() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { tts.speak(TEXT) }
        output.finishing.await()
        output.interrupt()
        assertThrows<KittenException.Interrupted> { speech.await() }
        assertEquals(SpeechState.IDLE, tts.state.value)
    }

    /** As when a text begins during a call. */
    @Test fun refusedStartPauses() = test(InterruptionBehavior.PAUSE) {
        prepare(FakeOutput(startError = KittenException.Interrupted()))
        val speech = async { tts.speak(TEXT) }
        tts.state.first { it == SpeechState.PAUSED }
        assertFalse(speech.isCompleted)
        assertTrue(tts.resume())
        assertEquals(100.milliseconds * PIECES, speech.await().audio)
    }

    /** The focus may be there already, and be lost again. */
    @Test fun interruptionBeforeTheFirstPiece() {
        for (behaviour in InterruptionBehavior.entries) test(behaviour) {
            val output = prepare(FakeOutput())
            model.holdAt(0)
            val speech = async { tts.speak(TEXT) }
            model.held.await()
            tts.pause()
            assertTrue(tts.resume())
            output.interrupt()
            if (behaviour == InterruptionBehavior.PAUSE) {
                tts.state.first { it == SpeechState.PAUSED }
                assertTrue(tts.resume())
                model.release()
                speech.await()
            } else { // at once, although the model still computes
                withTimeout(5.seconds) { assertThrows<KittenException.Interrupted> { speech.await() } }
                assertFalse(output.started)
            }
            assertEquals(SpeechState.IDLE, tts.state.value)
        }
    }

    /** Whoever watches the state could wait for the output there, which would wait for ever. */
    @Test fun stateDoesNotChangeOnTheOutputsThread() = test(InterruptionBehavior.PAUSE) {
        val output = prepare(FakeOutput(holdsFinish = true))
        val threads = CopyOnWriteArrayList<String>()
        val watching = launch(Dispatchers.Unconfined) {
            tts.state.collect {
                if (it == SpeechState.PAUSED) {
                    threads += Thread.currentThread().name.substringBefore(' ')
                    runBlocking { withTimeout(5.seconds) { assertTrue(tts.resume()) } }
                    threads += Thread.currentThread().name.substringBefore(' ')
                }
            }
        }
        val speech = async { tts.speak(TEXT) }
        output.finishing.await()
        OUTPUT_THREAD.executor.execute { output.interrupt() }
        while (threads.size < 2) delay(1.milliseconds)
        assertFalse("$threads", "output" in threads)
        output.releaseAll()
        speech.await()
        watching.cancel()
    }

    /** Nor when the output ends the speech, by an interruption or because it cannot go on. */
    @Test fun endDoesNotComeOnTheOutputsThread() {
        for (cannotGoOn in listOf(false, true)) test {
            val output = FakeOutput(holdsFinish = true)
            val speech = paused(output)
            val threads = CopyOnWriteArrayList<String>()
            watchers += launch(Dispatchers.Unconfined) {
                tts.state.collect { if (it == SpeechState.IDLE) threads += Thread.currentThread().name }
            }
            if (cannotGoOn) {
                output.resumeError = IllegalStateException("no speaker")
                assertFalse(tts.resume())
                assertThrows<KittenException.AudioOutput> { speech.await() }
            } else {
                assertTrue(tts.resume())
                OUTPUT_THREAD.executor.execute { output.interrupt() }
                assertThrows<KittenException.Interrupted> { speech.await() }
            }
            assertEquals(SpeechState.IDLE, tts.state.value) // already
            while (threads.isEmpty()) delay(1.milliseconds)
            assertEquals(1, threads.size)
            assertFalse("$threads", threads[0].startsWith("output"))
        }
    }

    /** The end and a pause on two threads: nobody sees the pause after the end. */
    @Test fun nothingComesAfterTheEnd() = test {
        repeat(2000) { i ->
            val output = prepare(FakeOutput(holdsFinish = true))
            val states = CopyOnWriteArrayList<SpeechState>()
            val speech = async { runCatching { tts.speak(SENTENCE) } }
            output.finishing.await()
            val watching = launch(Dispatchers.Unconfined) { tts.state.collect { states += it } }
            val pausing = launch { tts.pause() }
            waitFor(100.nanoseconds * (i % 100))
            output.interrupt()
            speech.await()
            pausing.join()
            assertEquals(SpeechState.IDLE, tts.state.value)
            // The watcher may be told a little later.
            withTimeout(5.seconds) { while (states.last() != SpeechState.IDLE) delay(1.milliseconds) }
            watching.cancel()
            assertEquals("$states", 1, states.count { it == SpeechState.IDLE })
        }
    }

    // Words

    @Test fun noWordDuringAPauseAndEachOnce() = test {
        val output = prepare(FakeOutput(holdsFinish = true, heard = 0))
        val words = CopyOnWriteArrayList<String>()
        val speech = async { tts.speak(TEXT) { words += it.text } }
        output.finishing.await()
        for (count in 1..<allWords.size) {
            output.heard = (count - 1) * 1200L + 1
            while (words.size < count) delay(1.milliseconds)
            tts.pause()
            output.heard += 1200
            delay(10.milliseconds)
            assertEquals(allWords.take(count), words)
            output.heard -= 1200 // the output goes back a little
            assertTrue(tts.resume())
        }
        output.releaseAll()
        speech.await()
        assertEquals(allWords, words)
    }

    /** The word is on its way to a thread that is busy, and that then pauses. */
    @Test fun noWordAfterAPauseOnTheCallersThread() = test {
        val output = prepare(FakeOutput(holdsFinish = true, heard = 0))
        val words = CopyOnWriteArrayList<String>()
        runBlocking {
            val speech = async { tts.speak(TEXT) { words += it.text } }
            output.finishing.await()
            output.heard = 1
            Thread.sleep(50) // by now, it waits for this thread
            tts.pause()
            delay(50.milliseconds)
            assertEquals(emptyList<String>(), words)
            assertTrue(tts.resume())
            output.releaseAll()
            speech.await()
        }
        assertEquals(allWords, words)
    }

    @Test fun pauseFromAWord() = test {
        val words = CopyOnWriteArrayList<String>()
        val speech = async { tts.speak(TEXT) { words += it.text; if (words.size == 3) tts.pause() } }
        tts.state.first { it == SpeechState.PAUSED }
        delay(20.milliseconds)
        assertEquals(allWords.take(3), words)
        assertTrue(tts.resume())
        speech.await()
        assertEquals(allWords, words)
    }

    @Test fun pausesDoNotCount() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { tts.speak(TEXT) }
        output.finishing.await()
        tts.pause()
        delay(1.seconds)
        tts.resume()
        output.releaseAll()
        val result = speech.await()
        assertEquals(100.milliseconds * PIECES, result.audio)
        assertTrue("$result", result.computing < 1.seconds && result.firstAudio < 1.seconds)
    }

    // Races

    /** `resume` runs later than it is called, but it does not overtake a pause that is called after it. */
    @Test fun theLatestCallCounts() = test {
        repeat(300) {
            val output = FakeOutput(holdsFinish = true)
            val speech = paused(output)
            val resuming = async(start = CoroutineStart.UNDISPATCHED) { tts.resume() }
            tts.pause()
            resuming.await()
            assertEquals(SpeechState.PAUSED, tts.state.value)
            assertTrue(output.paused)
            assertTrue(tts.resume())
            tts.stop()
            speech.await()
        }
    }

    @Test fun cancelledResumeLeavesNoWrongState() = test {
        repeat(300) { i ->
            val output = FakeOutput(holdsFinish = true)
            val speech = paused(output)
            val resuming = async { tts.resume() }
            waitFor(1.microseconds * i)
            resuming.cancel()
            resuming.join()
            tts.resume()
            withTimeout(5.seconds) { tts.state.first { it == SpeechState.SPEAKING } }
            assertFalse(output.paused)
            tts.stop()
            speech.await()
        }
    }

    @Test fun pauseAtTheEndOfTheText() = test {
        repeat(300) { i ->
            val speech = async { tts.speak(SENTENCE) { } }
            waitFor(3.microseconds * i)
            tts.pause()
            // Either it has ended, or it waits until it may go on.
            while (!speech.isCompleted) {
                tts.resume()
                delay(1.milliseconds)
            }
            assertTrue(speech.await().audio > Duration.ZERO)
            assertEquals(SpeechState.IDLE, tts.state.value)
        }
    }

    @Test fun randomCalls() {
        for (seed in 0..<400) test(InterruptionBehavior.entries[seed % 2]) {
            val random = Random(seed)
            val states = watchStates()
            val all = List(3) {
                val output = prepare(FakeOutput(consumes = random.nextBoolean()))
                val words = CopyOnWriteArrayList<String>()
                val speech = async { runCatching { tts.speak(TEXT) { words += it.text } } }
                repeat(random.nextInt(8)) {
                    waitFor(random.nextInt(400).microseconds)
                    when (random.nextInt(8)) {
                        0, 1, 2 -> tts.pause()
                        3, 4 -> launch { tts.resume() }
                        5 -> output.refuses = !output.refuses
                        6 -> if (output.started) output.interrupt()
                        else -> if (random.nextInt(4) == 0) tts.stop()
                    }
                }
                output.refuses = false
                speech to words
            }
            // The newest may be paused, or its output full. It need not be the last, since they begin on many threads.
            while (!all.all { it.first.isCompleted }) {
                tts.resume()
                outputs.forEach { it.releaseAll() }
                delay(1.milliseconds)
            }
            for ((speech, words) in all) {
                val error = speech.await().exceptionOrNull()
                assertTrue("$seed: $error", error == null || error is KittenException)
                assertEquals("$seed", allWords.take(words.size), words)
            }
            assertEquals("$seed", SpeechState.IDLE, tts.state.value)
            assertTrue("$seed", states.isNotEmpty())
        }
    }

    // Helpers

    /** A speech whose sound is there, and that is paused. */
    private suspend fun Setup.paused(output: FakeOutput): Deferred<SpeechResult> {
        prepare(output)
        val speech = async { tts.speak(TEXT) }
        output.finishing.await()
        tts.pause()
        return speech
    }

    private fun Setup.watchStates(): List<SpeechState> {
        val states = CopyOnWriteArrayList<SpeechState>()
        val watching = launch(Dispatchers.Unconfined) { tts.state.collect { states += it } }
        watchers += watching
        return states
    }

    private suspend fun Flow<SpeechPiece>.countPieces(each: () -> Unit): Int {
        var count = 0
        collect { count++; each() }
        return count
    }

    private fun waitFor(time: Duration) {
        val start = TimeSource.Monotonic.markNow()
        while (start.elapsedNow() < time) Thread.onSpinWait()
    }
}

class PlaceToResumeTest {
    @Test fun goesBackToWhatWasHeard() {
        assertEquals(48_000, placeToResume(0, played = 50_000, heard = 48_000, isCutOff = false))
        assertEquals(50_000, placeToResume(0, played = 50_000, heard = 50_000, isCutOff = false))
    }

    /** What was on its way is still heard. */
    @Test fun goesBackByAFifthOfASecondAtMost() {
        assertEquals(45_200, placeToResume(0, played = 50_000, heard = 40_000, isCutOff = false))
    }

    @Test fun nothingIsLostWithTheHeadphones() {
        assertEquals(40_000, placeToResume(0, played = 50_000, heard = 40_000, isCutOff = true))
    }

    /** Otherwise, many short pauses would go back further and further. */
    @Test fun neverGoesBackBeforeTheLatestPause() {
        assertEquals(50_000, placeToResume(50_000, played = 50_000, heard = 44_000, isCutOff = false))
        assertEquals(50_000, placeToResume(50_000, played = 51_000, heard = 44_000, isCutOff = true))
        assertEquals(0, placeToResume(0, played = 100, heard = -5_900, isCutOff = false))
    }
}
