package io.github.whyisitworking.kittenoxide

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.measureTime

/** [PIECES] pieces. */
private const val TEXT = "A long text."

/** One piece. */
private const val SENTENCE = "Hello there."
private const val PIECES = 6
private val nothing = SpeechResult(Duration.ZERO, Duration.ZERO, Duration.ZERO, Accelerator.CPU)

/** `speak` and `stop` with the real [Engine], but a fake model and a fake output. */
class SpeakTest {
    @Test fun returnsAfterTheLastSample() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { tts.speak(TEXT) }
        output.finishing.await()
        delay(50.milliseconds)
        assertFalse(speech.isCompleted)
        output.releaseAll()
        val result = speech.await()
        assertEquals(PIECES * FakeModel.PIECE, output.samples)
        assertEquals(output.audio, result.audio)
        assertTrue(result.computing > Duration.ZERO)
        assertTrue(result.firstAudio > Duration.ZERO)
        assertTrue(output.stopped)
    }

    @Test fun staysTwoPiecesAhead() = test {
        val output = prepare(FakeOutput(consumes = false))
        val speech = async { tts.speak(TEXT) }
        output.full.await()
        delay(200.milliseconds)
        assertTrue("${model.computed.get()}", model.computed.get() <= 3)
        tts.stop()
        assertEquals(output.audio, speech.await().audio)
    }

    @Test fun stopReturnsNormally() = atEveryMoment { output, speech ->
        tts.stop()
        assertTrue(output.stopped)
        soon { speech.await() }
    }

    @Test fun stopBeforeTheFirstPiece() = test {
        val output = prepare(FakeOutput())
        model.holdAt(0)
        val speech = async { tts.speak(TEXT) }
        model.held.await()
        tts.stop()
        assertEquals(nothing, speech.await())
        assertFalse(output.started)
    }

    @Test fun cancelThrowsCancellation() = atEveryMoment { output, speech ->
        speech.cancel()
        assertTrue(output.stopped) // before the coroutine has run again
        soon {
            assertThrows<CancellationException> { speech.await() }
            speech.join()
        }
    }

    /** As in an app: the thread of the coroutine may be busy when another one cancels it. */
    @Test fun cancelSilencesWithoutTheCoroutinesThread() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val executor = Executors.newSingleThreadExecutor()
        val busy = CountDownLatch(1)
        try {
            val speech = async(executor.asCoroutineDispatcher()) { tts.speak(SENTENCE) }
            output.finishing.await()
            executor.execute { busy.await() }
            speech.cancel()
            assertTrue(output.stopped)
        } finally {
            busy.countDown()
            executor.shutdown()
        }
    }

    @Test fun interruptionThrowsInterrupted() = atEveryMoment { output, speech ->
        output.interrupt()
        assertTrue(output.stopped)
        soon { assertThrows<KittenException.Interrupted> { speech.await() } }
        // Late news from an old output does not touch a new speech.
        model.release()
        val newer = prepare(FakeOutput(holdsFinish = true))
        val next = async { tts.speak(SENTENCE) }
        newer.finishing.await()
        output.interrupt()
        assertFalse(newer.stopped)
        newer.releaseAll()
        assertTrue(next.await().audio > Duration.ZERO)
    }

    @Test fun closeThrowsClosed() = atEveryMoment { output, speech ->
        tts.close()
        assertTrue(output.stopped)
        soon { assertThrows<KittenException.Closed> { speech.await() } }
        assertThrows<KittenException.Closed> { tts.speak(SENTENCE) }
    }

    @Test fun newSpeakReplacesTheOld() = atEveryMoment { output, speech ->
        val newer = prepare(FakeOutput(holdsFinish = true))
        val second = async { tts.speak(SENTENCE) }
        soon { assertThrows<KittenException.Replaced> { speech.await() } }
        assertTrue(output.stopped)

        // The old one is over, and all that it says from now on is ignored.
        model.release()
        newer.finishing.await()
        output.interrupt()
        speech.cancel()
        delay(20.milliseconds)
        assertFalse(newer.stopped)
        newer.releaseAll()
        assertEquals(newer.audio, second.await().audio)
    }

    @Test fun newStreamReplacesSpeak() = atEveryMoment { output, speech ->
        model.release()
        assertEquals(1, tts.stream(SENTENCE).toList().size)
        assertTrue(output.stopped)
        assertThrows<KittenException.Replaced> { speech.await() }
    }

    @Test fun badInputDoesNotEndTheCurrentSpeech() = test {
        val output = prepare(FakeOutput(holdsFinish = true))
        val speech = async { tts.speak(SENTENCE) }
        output.finishing.await()
        assertThrows<KittenException.UnknownVoice> { tts.speak(SENTENCE, voice = "nobody") }
        assertThrows<KittenException.SpeedOutOfRange> { tts.speak(SENTENCE, speed = 5f) }
        assertFalse(output.stopped)
        output.releaseAll()
        speech.await()
    }

    @Test fun nothingToSay() = test {
        assertEquals(nothing, tts.speak(""))
        assertFalse(outputs.any { it.started })
    }

    @Test fun startFailure() = test {
        val output = prepare(FakeOutput(startError = IllegalStateException("no speaker")))
        val error = assertThrows<KittenException.AudioOutput> { tts.speak(TEXT) }
        assertTrue(error.message!!, "no speaker" in error.message!!)
        assertTrue(output.stopped)
        assertTrue(tts.speak(SENTENCE).audio > Duration.ZERO)
    }

    /** As when another app does not give the audio focus away. */
    @Test fun refusedStartThrowsInterrupted() = test {
        val output = prepare(FakeOutput(startError = KittenException.Interrupted()))
        assertThrows<KittenException.Interrupted> { tts.speak(TEXT) }
        assertTrue(output.stopped)
    }

    @Test fun engineFailure() = test {
        val output = prepare(FakeOutput())
        model.failAt = 1
        assertThrows<KittenException.Engine> { tts.speak(TEXT) }
        assertTrue(output.stopped)
        model.failAt = null
        assertTrue(tts.speak(SENTENCE).audio > Duration.ZERO)
    }

    @Test fun stopEndsAStream() = test {
        // While it computes.
        model.holdAt(1)
        val reading = async { tts.stream(TEXT).toList() }
        model.held.await()
        tts.stop()
        assertEquals(1, reading.await().size)
        model.release()

        // Between two pieces, also if there is a newer speech by the time it asks.
        var pieces = 0
        tts.stream(TEXT).collect {
            pieces++
            tts.stop()
            tts.speak(SENTENCE)
        }
        assertEquals(1, pieces)
    }

    @Test fun stopWithoutASpeech() = test {
        tts.stop()
        assertTrue(tts.speak(SENTENCE).audio > Duration.ZERO)
        tts.stop()
        assertTrue(tts.speak(SENTENCE).audio > Duration.ZERO)
    }

    @Test fun anAcceleratorCountsOnlyForEveryPiece() = test {
        assertEquals(Accelerator.CPU, tts.speak(TEXT).accelerator)
        model.gpuPieces = 0..<PIECES
        assertEquals(Accelerator.GPU, tts.speak(TEXT).accelerator)
        assertEquals(Accelerator.GPU, tts.accelerator)
        assertEquals(Accelerator.CPU, tts.speak("").accelerator)
        model.gpuPieces = 0..<PIECES - 1 // it failed on the way
        assertEquals(Accelerator.CPU, tts.speak(TEXT).accelerator)
        assertEquals(Accelerator.CPU, tts.accelerator)
        model.gpuPieces = 1..<PIECES
        assertEquals(Accelerator.CPU, tts.speak(TEXT).accelerator)
    }

    // Helpers

    private enum class Moment { COMPUTING, FULL, FINISHING }

    /** Fails rather than hangs. */
    private fun test(body: suspend Setup.() -> Unit) = runBlocking(Dispatchers.Default) {
        withTimeout(20.seconds) { supervisorScope { Setup(this).use { it.body() } } }
    }

    /** For a speech that computes, one whose output has enough for now, and one that waits for the end of the sound. */
    private fun atEveryMoment(body: suspend Setup.(FakeOutput, Deferred<SpeechResult>) -> Unit) {
        for (moment in Moment.entries) test {
            val output = prepare(FakeOutput(consumes = moment != Moment.FULL, holdsFinish = true))
            if (moment == Moment.COMPUTING) model.holdAt(1)
            val speech = async { tts.speak(TEXT) }
            when (moment) {
                Moment.COMPUTING -> model.held.await()
                Moment.FULL -> output.full.await()
                Moment.FINISHING -> output.finishing.await()
            }
            body(output, speech)
        }
    }

    /** For answers that must not wait for the piece that is being computed, nor for the sound. */
    private suspend fun soon(body: suspend () -> Unit) {
        val took = measureTime { body() }
        assertTrue("$took", took < 50.milliseconds)
    }
}

private class Setup(scope: CoroutineScope) : CoroutineScope by scope, AutoCloseable {
    val model = FakeModel()
    val outputs = CopyOnWriteArrayList<FakeOutput>()

    /** For the next speeches. When there is none left, they get one that plays everything at once. */
    private val prepared = ConcurrentLinkedQueue<FakeOutput>()

    val tts = KittenTts(Engine(model, listOf("one", "two"), null, Executors.newSingleThreadExecutor())) {
        (prepared.poll() ?: FakeOutput()).also { outputs += it }
    }

    fun prepare(output: FakeOutput) = output.also { prepared += it }

    override fun close() {
        model.release()
        tts.close()
    }
}

/** Gives pieces of silence. */
private class FakeModel : SpeechModel {
    /** The pieces that the GPU computes. */
    @Volatile var gpuPieces = IntRange.EMPTY
    @Volatile var failAt: Int? = null
    val computed = AtomicInteger()

    /** Whether it has come to the piece of [holdAt]. */
    val held = CompletableDeferred<Unit>()
    private val released = CountDownLatch(1)
    @Volatile private var heldPiece: Int? = null

    // On the engine's thread.
    private var count = 0
    private var next = 0

    override val accelerator get() = if (next - 1 in gpuPieces) Accelerator.GPU else Accelerator.CPU

    /** Computes this piece until [release]. */
    fun holdAt(piece: Int) { heldPiece = piece }

    fun release() = released.countDown()

    override fun start(text: String, voice: String?, speed: Float) {
        count = when (text) { "" -> 0; TEXT -> PIECES; else -> 1 }
        next = 0
    }

    override fun next(): FloatArray? {
        if (next == failAt) throw KittenException.Engine("a test")
        if (next == heldPiece) {
            held.complete(Unit)
            released.await()
        }
        if (next == count) return null
        next++
        computed.incrementAndGet()
        return FloatArray(PIECE)
    }

    override fun free() = Unit

    companion object {
        const val PIECE = 2400
    }
}

/** Plays everything at once, or keeps it. */
private class FakeOutput(
    private val consumes: Boolean = true,
    private val holdsFinish: Boolean = false,
    private val startError: Exception? = null,
) : AudioOutput {
    @Volatile var started = false
        private set
    @Volatile var stopped = false
        private set
    @Volatile var samples = 0
        private set
    private var pieces = 0
    private lateinit var onInterruption: () -> Unit
    private val released = CompletableDeferred<Unit>()

    /** Whether it holds a caller of [enqueue]. */
    val full = CompletableDeferred<Unit>()
    val finishing = CompletableDeferred<Unit>()
    val audio get() = (samples.toDouble() / KittenTts.SAMPLE_RATE).seconds

    override suspend fun start(onInterruption: () -> Unit) {
        startError?.let { throw it }
        check(!started)
        this.onInterruption = onInterruption
        started = true
    }

    override suspend fun enqueue(samples: FloatArray) {
        this.samples += samples.size
        if (++pieces < 3 || consumes) return
        full.complete(Unit)
        withContext(NonCancellable) { released.await() } // only `stop` ends it, as in the real one
    }

    override suspend fun finish() {
        finishing.complete(Unit)
        if (holdsFinish) withContext(NonCancellable) { released.await() }
    }

    override fun stop() {
        stopped = true
        releaseAll()
    }

    fun interrupt() = onInterruption()

    fun releaseAll() { released.complete(Unit) }
}

private suspend inline fun <reified E : Throwable> assertThrows(crossinline body: suspend () -> Unit): E {
    try {
        body()
    } catch (e: Throwable) {
        if (e is E) return e
        throw e
    }
    fail("${E::class.simpleName} expected")
    error("not reached")
}
