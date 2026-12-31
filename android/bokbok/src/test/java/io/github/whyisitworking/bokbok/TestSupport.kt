package io.github.whyisitworking.bokbok

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import java.io.File
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds

/** [PIECES] pieces. */
internal const val TEXT = "A long text."

/** One piece. */
internal const val SENTENCE = "Hello there."
internal const val PIECES = 6

/** Two in each piece, one right after another. */
internal val ALL_WORDS = List(2 * PIECES) { "word $it" }

/** The model's own. */
internal val VOICES = listOf("one", "two")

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

    private fun newThread() = Executors.newSingleThreadExecutor { Thread(it, "engine") }
    val tts = BokbokTts(Engine(model, VOICES, newThread()), interruptions) {
        (prepared.poll() ?: FakeOutput()).also { outputs += it }
    }

    /** Another engine for the same model and outputs, with the rules of [ChatterboxTts]. */
    val chatterbox = ChatterboxTts(Engine(model, VOICES, newThread(), ::checkedPlainVoice), interruptions) {
        (prepared.poll() ?: FakeOutput()).also { outputs += it }
    }

    fun prepare(output: FakeOutput) = output.also { prepared += it }

    override fun close() {
        watchers.forEach { it.cancel() }
        model.release()
        tts.close()
        chatterbox.close()
    }
}

/** Gives pieces of [sample], with two words in each. */
internal class FakeModel : SpeechModel {
    /** The pieces that the GPU computes. */
    @Volatile var gpuPieces = IntRange.EMPTY
    @Volatile var failAt: Int? = null
    @Volatile var sample = 0f
    @Volatile override var acceleratorProblem: String? = null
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

    /** The voices and the manners of the texts that it has begun. */
    val starts = CopyOnWriteArrayList<Pair<String?, Manner>>()

    /** The ones that were added. */
    private val added = mutableListOf<String>()

    /** The file has the name of the voice, and need not exist. */
    override fun addVoice(file: File): List<String> {
        if (file.name == "damaged") throw BokbokException.Engine("a test")
        // As the library, which ignores the case of A to Z only.
        fun small(name: String) = name.map { if (it in 'A'..'Z') it + 32 else it }
        added.removeAll { small(it) == small(file.name) }
        added += file.name
        return VOICES + added
    }

    override fun removeVoice(name: String): List<String> {
        if (!added.remove(name)) throw BokbokException.Engine("a voice of the model")
        return VOICES + added
    }

    override fun start(text: String, voice: String?, manner: Manner) {
        starts += voice to manner
        count = when (text) { "" -> 0; TEXT -> PIECES; else -> 1 }
        next = 0
    }

    override fun next(): SpeechPiece? {
        if (next == failAt) throw BokbokException.Engine("a test")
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
    val audio get() = (samples.toDouble() / BokbokTts.SAMPLE_RATE).seconds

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
