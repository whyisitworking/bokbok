package io.github.whyisitworking.kittenoxide

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.withTimeoutOrNull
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
import kotlin.coroutines.CoroutineContext
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.measureTime

/** [PIECES] pieces. */
internal const val TEXT = "A long text."

/** One piece. */
internal const val SENTENCE = "Hello there."
internal const val PIECES = 6

/** Two in each piece, one right after another. */
private val ALL_WORDS = List(2 * PIECES) { "word $it" }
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
        assertThrows<KittenException.UnknownVoice> { tts.speak(SENTENCE, voice = "nobody:1+nobody:1") }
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

    /** On the engine's thread, a collector that waits for the engine would wait for ever. */
    @Test fun unconfinedCollectorDoesNotGetTheEnginesThread() = test {
        val results = CopyOnWriteArrayList<SpeechResult>()
        val threads = CopyOnWriteArrayList<String>()
        withContext(Dispatchers.Unconfined) {
            assertThrows<KittenException.Replaced> {
                tts.stream(TEXT).collect {
                    threads += Thread.currentThread().name.substringBefore(' ')
                    results += runBlocking { withTimeout(5.seconds) { tts.speak(SENTENCE) } }
                }
            }
            model.failAt = 0
            try {
                tts.stream(TEXT).toList()
            } catch (_: KittenException.Engine) {
                threads += Thread.currentThread().name.substringBefore(' ')
            }
        }
        assertEquals(1, results.size)
        assertEquals(2, threads.size)
        assertFalse("$threads", "engine" in threads)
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

    // Words

    @Test fun wordsFollowTheOutput() = test {
        val output = prepare(FakeOutput(holdsFinish = true, heard = 0))
        val words = CopyOnWriteArrayList<String>()
        val speech = async { tts.speak(TEXT) { words += it.text } }
        output.finishing.await() // all has been computed
        delay(50.milliseconds)
        assertEquals(emptyList<String>(), words)
        for ((heard, expected) in listOf(1 to 1, 1200 to 1, 1201 to 2, 1201 to 2, 2400 to 2, 6100 to 6)) {
            output.heard = heard.toLong()
            while (words.size < expected) delay(1.milliseconds)
            delay(50.milliseconds) // for one too many
            assertEquals("$heard", ALL_WORDS.take(expected), words)
        }
        output.releaseAll()
        speech.await()
        assertEquals(ALL_WORDS, words)
    }

    /** The output may be done before it has said that the last word has begun. */
    @Test fun lastWordComesBeforeSpeakReturns() = test {
        repeat(100) {
            prepare(FakeOutput(heard = 0))
            val words = CopyOnWriteArrayList<String>()
            tts.speak(TEXT) { words += it.text }
            assertEquals(ALL_WORDS, words)
        }
    }

    @Test fun noWordAfterTheEnd() {
        val endings = listOf<suspend Setup.(FakeOutput, Deferred<SpeechResult>) -> Unit>(
            { _, _ -> tts.stop() },
            { _, speech -> speech.cancel() },
            { output, _ -> output.interrupt() },
            { _, _ -> tts.close() },
            { _, _ -> model.release(); tts.stream(SENTENCE).toList() },
            { _, _ -> model.release(); tts.speak(SENTENCE) },
        )
        for (end in endings) {
            val words = CopyOnWriteArrayList<String>()
            atEveryMoment(onWord = { words += it.text }) { output, speech ->
                words.clear()
                output.heard = 1
                while (words.isEmpty()) delay(1.milliseconds)
                end(output, speech)
                output.heard = Long.MAX_VALUE
                speech.join()
                delay(20.milliseconds)
                assertEquals(ALL_WORDS.take(1), words)
            }
        }
    }

    @Test fun stopFromAWord() = test {
        val words = CopyOnWriteArrayList<String>()
        val result = tts.speak(TEXT) {
            words += it.text
            if (words.size == 3) tts.stop()
        }
        assertEquals(ALL_WORDS.take(3), words)
        assertTrue(result.audio > Duration.ZERO)
    }

    @Test fun exceptionInAWordEndsTheSpeech() {
        for (error in listOf(IllegalStateException("of the app"), CancellationException("of the app"))) {
            var words = 0
            atEveryMoment(onWord = { if (++words == 2) throw error }) { output, speech ->
                words = 0
                output.heard = 1300
                val thrown = runCatching { speech.await() }.exceptionOrNull()
                assertEquals(error.javaClass, thrown?.javaClass)
                assertEquals("of the app", thrown?.message)
                assertTrue(output.stopped)
                assertEquals(2, words)
                model.release()
                assertTrue(tts.speak(SENTENCE).audio > Duration.ZERO)
            }
        }
    }

    /** Not lost, although the speech has ended well. */
    @Test fun exceptionAfterStop() = test {
        assertThrows<IllegalStateException> {
            tts.speak(TEXT) {
                tts.stop()
                error("of the app")
            }
        }
    }

    @Test fun nobodyAsksForWords() = test {
        val output = prepare(FakeOutput(heard = 0))
        tts.speak(TEXT)
        assertEquals(0, output.waits.get())
    }

    /** So that an app can change what it shows. */
    @Test fun wordsComeOnTheCallersThread() = test {
        val executor = Executors.newSingleThreadExecutor { Thread(it, "caller") }
        try {
            val threads = CopyOnWriteArrayList<String>()
            withContext(executor.asCoroutineDispatcher()) {
                tts.speak(TEXT) { threads += Thread.currentThread().name.substringBefore(' ') }
            }
            assertEquals(List(ALL_WORDS.size) { "caller" }, threads)
        } finally {
            executor.shutdown()
        }
    }

    /** Without a thread of the caller, it would be the one that plays. The second is like that of coroutine tests. */
    @Test fun unconfinedCallerDoesNotGetTheOutputsThread() = test {
        val goesOnWhereItIs = object : CoroutineDispatcher() {
            override fun isDispatchNeeded(context: CoroutineContext) = false
            override fun dispatch(context: CoroutineContext, block: Runnable) = block.run()
        }
        for (dispatcher in listOf(Dispatchers.Unconfined, goesOnWhereItIs)) {
            val threads = CopyOnWriteArrayList<String>()
            prepare(FakeOutput(heard = 0)).also { output ->
                launch { while (!output.stopped) { output.heard += 100; delay(1.milliseconds) } }
            }
            withContext(dispatcher) {
                tts.speak(TEXT) { threads += Thread.currentThread().name.substringBefore(' ') }
            }
            assertEquals(ALL_WORDS.size, threads.size)
            assertFalse("$threads", "output" in threads)
        }
    }

    /** Also if the caller has one thread only, such as the main one. */
    @Test fun slowWordDoesNotHoldUpTheSound() = test {
        val output = prepare(FakeOutput())
        val executor = Executors.newSingleThreadExecutor()
        val busy = CountDownLatch(1)
        try {
            val words = CopyOnWriteArrayList<String>()
            val speech = async(executor.asCoroutineDispatcher()) {
                tts.speak(TEXT) {
                    words += it.text
                    busy.await()
                }
            }
            val isPlayed = withTimeoutOrNull(10.seconds) { output.finishing.await() } != null
            assertEquals(PIECES * FakeModel.PIECE, output.samples)
            assertTrue(isPlayed)
            assertEquals(ALL_WORDS.take(1), words)
            assertFalse(speech.isCompleted)
            busy.countDown()
            speech.await()
            assertEquals(ALL_WORDS, words)
        } finally {
            busy.countDown()
            executor.shutdown()
        }
    }

    /** What ends a speech silences it even then, and nothing comes after the word that is running. */
    @Test fun endWhileAWordHoldsTheCallersThread() {
        val endings =
            listOf<Setup.(Deferred<SpeechResult>) -> Unit>({ tts.stop() }, { it.cancel() }, { tts.close() })
        for (end in endings) test {
            val output = prepare(FakeOutput(holdsFinish = true))
            val executor = Executors.newSingleThreadExecutor()
            val busy = CountDownLatch(1)
            try {
                val words = AtomicInteger()
                val speech = async(executor.asCoroutineDispatcher()) {
                    tts.speak(TEXT) {
                        words.incrementAndGet()
                        busy.await()
                    }
                }
                output.finishing.await()
                while (words.get() == 0) delay(1.milliseconds)
                end(speech)
                assertTrue(output.stopped)
                busy.countDown()
                speech.join()
                assertEquals(1, words.get())
            } finally {
                busy.countDown()
                executor.shutdown()
            }
        }
    }

    @Test fun streamHasTheWords() = test {
        val pieces = tts.stream(TEXT).toList()
        assertEquals(ALL_WORDS, pieces.flatMap { it.words }.map { it.text })
        assertEquals(List(ALL_WORDS.size) { 50.milliseconds * it }, pieces.flatMap { it.words }.map { it.start })
        assertEquals(List(ALL_WORDS.size) { 50.milliseconds * (it + 1) }, pieces.flatMap { it.words }.map { it.end })
    }

    // Helpers

    private enum class Moment { COMPUTING, FULL, FINISHING }

    /** For a speech that computes, one whose output has enough for now, and one that waits for the end of the sound. */
    private fun atEveryMoment(
        onWord: ((SpokenWord) -> Unit)? = null, body: suspend Setup.(FakeOutput, Deferred<SpeechResult>) -> Unit,
    ) {
        for (moment in Moment.entries) test {
            val output = prepare(FakeOutput(consumes = moment != Moment.FULL, holdsFinish = true, heard = 0))
            if (moment == Moment.COMPUTING) model.holdAt(1)
            val speech = async { tts.speak(TEXT, onWord = onWord) }
            when (moment) {
                Moment.COMPUTING -> model.held.await()
                Moment.FULL -> output.full.await()
                Moment.FINISHING -> output.finishing.await()
            }
            body(output, speech)
        }
    }

    /** For answers that must not wait for the piece that is being computed, nor for the sound: both never end. */
    private suspend fun soon(body: suspend () -> Unit) {
        val took = measureTime { body() }
        assertTrue("$took", took < 5.seconds)
    }
}

/** Fails rather than hangs. */
internal fun test(
    interruptions: InterruptionBehavior = InterruptionBehavior.STOP, body: suspend Setup.() -> Unit,
) = runBlocking(Dispatchers.Default) {
    withTimeout(60.seconds) { supervisorScope { Setup(this, interruptions).use { it.body() } } }
}

internal class Setup(scope: CoroutineScope, interruptions: InterruptionBehavior = InterruptionBehavior.STOP) :
    CoroutineScope by scope, AutoCloseable {
    val model = FakeModel()
    val outputs = CopyOnWriteArrayList<FakeOutput>()

    /** They would run for ever. */
    val watchers = mutableListOf<Job>()

    /** For the next speeches. When there is none left, they get one that plays everything at once. */
    private val prepared = ConcurrentLinkedQueue<FakeOutput>()

    private val thread = Executors.newSingleThreadExecutor { Thread(it, "engine") }
    val tts = KittenTts(Engine(model, listOf("one", "two"), null, thread), interruptions) {
        (prepared.poll() ?: FakeOutput()).also { outputs += it }
    }

    fun prepare(output: FakeOutput) = output.also { prepared += it }

    override fun close() {
        watchers.forEach { it.cancel() }
        model.release()
        tts.close()
    }
}

/** Gives pieces of [sample], with two words in each. */
internal class FakeModel : SpeechModel {
    /** The pieces that the GPU computes. */
    @Volatile var gpuPieces = IntRange.EMPTY
    @Volatile var failAt: Int? = null
    @Volatile var sample = 0f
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

    override fun next(): SpeechPiece? {
        if (next == failAt) throw KittenException.Engine("a test")
        if (next == heldPiece) {
            held.complete(Unit)
            released.await()
        }
        if (next == count) return null
        val start = next++ * PIECE.toLong()
        computed.incrementAndGet()
        val words = List(2) {
            val word = start + it * PIECE / 2
            SpokenWord(ALL_WORDS[2 * (next - 1) + it], 0..0, word, word + PIECE / 2)
        }
        return SpeechPiece(FloatArray(PIECE) { sample }, words)
    }

    override fun free() = Unit

    companion object {
        const val PIECE = 2400
    }
}

/** Plays everything at once, or keeps it. [heard] is its clock: how many samples have been heard. */
internal class FakeOutput(
    private val consumes: Boolean = true,
    private val holdsFinish: Boolean = false,
    private val startError: Exception? = null,
    @Volatile var heard: Long = Long.MAX_VALUE,
) : AudioOutput {
    /** How many times somebody has asked for the clock. */
    val waits = AtomicInteger()
    @Volatile var started = false
        private set
    @Volatile var stopped = false
        private set
    @Volatile var samples = 0
        private set

    /** Whether the system refuses the sound, and what makes it impossible to go on. */
    @Volatile var refuses = false
    @Volatile var resumeError: Exception? = null
    @Volatile var paused = false
        private set

    /** Every start, pause and answer to a resume. */
    val log = CopyOnWriteArrayList<String>()
    private var pieces = 0
    @Volatile override var onInterruption: (Exception?) -> Unit = {}
    private val released = CompletableDeferred<Unit>()

    /** Whether it holds a caller of [enqueue]. */
    val full = CompletableDeferred<Unit>()
    val finishing = CompletableDeferred<Unit>()
    val audio get() = (samples.toDouble() / KittenTts.SAMPLE_RATE).seconds

    override suspend fun start() {
        startError?.let { throw it }
        check(!started)
        log += if (paused) "start paused" else "start"
        started = true
    }

    override suspend fun enqueue(samples: FloatArray) {
        this.samples += samples.size
        if (++pieces < 3 || consumes) return
        full.complete(Unit)
        withContext(NonCancellable) { released.await() } // only `stop` ends it, as in the real one
    }

    override suspend fun waitUntilHeard(sample: Long) {
        waits.incrementAndGet()
        withContext(NonCancellable + OUTPUT_THREAD) {
            while ((paused || heard <= sample) && !released.isCompleted) delay(1.milliseconds)
        }
    }

    override suspend fun finish() {
        finishing.complete(Unit)
        withContext(NonCancellable) {
            if (holdsFinish) released.await()
            while (paused && !released.isCompleted) delay(1.milliseconds)
        }
        releaseAll()
    }

    /** Under a lock: the real one does all of this on its thread, one after another. */
    override fun pause() = synchronized(log) {
        paused = true
        log += "pause"
    }

    override fun resume(answer: (Result<Boolean>) -> Unit) {
        fun pauses() = log.count { it == "pause" }
        val before = pauses()
        OUTPUT_THREAD.executor.execute {
            val result = synchronized(log) {
                log += "resume"
                val goesOn = !refuses && pauses() == before
                resumeError?.let { Result.failure(it) } ?: Result.success(goesOn).also { if (goesOn) paused = false }
            }
            answer(result)
        }
    }

    override fun stop() {
        stopped = true
        releaseAll()
    }

    fun interrupt(error: Exception? = null) = onInterruption(error)

    fun releaseAll() { released.complete(Unit) }
}

/** Where the clock of every [FakeOutput] runs, as the player's does. */
internal val OUTPUT_THREAD = Executors.newSingleThreadExecutor { work ->
    Thread(work, "output").apply { isDaemon = true }
}.asCoroutineDispatcher()

internal suspend inline fun <reified E : Throwable> assertThrows(crossinline body: suspend () -> Unit): E {
    try {
        body()
    } catch (e: Throwable) {
        if (e is E) return e
        throw e
    }
    fail("${E::class.simpleName} expected")
    error("not reached")
}
