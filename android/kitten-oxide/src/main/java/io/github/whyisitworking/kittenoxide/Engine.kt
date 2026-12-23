package io.github.whyisitworking.kittenoxide

import android.os.Process
import kotlinx.coroutines.CancellableContinuation
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.coroutines.cancellation.CancellationException
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.time.Duration
import kotlin.time.measureTimedValue

/** A piece of speech, how long it took to compute, and what computed it. */
internal class Piece(val samples: FloatArray, val computing: Duration, val accelerator: Accelerator)

/**
 * The native engine on a thread of its own, which makes every native call: they compute for long and cannot be
 * interrupted, so they must not hold up the shared threads of coroutines.
 *
 * It serves one request at a time, the newest. Whatever ends a request also answers the call that waits for it, at
 * once; when the thread gets there, it finds nobody waiting and drops the result.
 */
internal class Engine private constructor(
    private val tts: Long,
    /** The first is the default. */
    val voices: List<String>,
    accelerator: Accelerator,
    val acceleratorProblem: String?,
    private val thread: ExecutorService,
) {
    /** The one in use. The CPU takes over if the GPU fails. */
    @Volatile var accelerator = accelerator
        private set

    /** Guards what follows. Coroutines are resumed without it, since that may run their code. */
    private val lock = Any()
    private var closed = false

    /** The number of the newest request, counted from 1. */
    private var newest = 0

    /** Whether the newest request is over: cancelled, ended, failed or read to the end. */
    private var over = true

    /** The call that waits for the thread. It always belongs to the newest request, which is not over. */
    private var waiting: CancellableContinuation<Piece?>? = null

    /** Begins a text and returns its number. Ends the request before, unless the voice or the speed is wrong. */
    suspend fun begin(text: String, voice: String?, speed: Float): Int {
        currentCoroutineContext().ensureActive()
        if (synchronized(lock) { closed }) throw KittenException.Closed()
        if (speed !in 0.5f..4f) throw KittenException.SpeedOutOfRange(speed)
        // By the library's own spelling, so that it cannot disagree about the name.
        val known = voice?.let {
            voices.firstOrNull { name -> name.equals(it, ignoreCase = true) } ?: throw KittenException.UnknownVoice(it)
        }

        val old: CancellableContinuation<Piece?>?
        val request: Int
        synchronized(lock) {
            if (closed) throw KittenException.Closed()
            old = takeWaiting()
            request = ++newest
            over = false
        }
        old?.resumeWithException(KittenException.Interrupted())
        try {
            onThread(request) {
                val utf8 = text.replace("\u0000", "").toByteArray() // C would take a NUL for the end
                if (Native.start(tts, utf8, known?.toByteArray(), speed) < 0) throw KittenException.Engine(lastError())
                null
            }
        } catch (e: Throwable) {
            end(request)
            throw e
        }
        return request
    }

    /** Computes the next piece of a request, or returns null at the end. One call at a time. */
    suspend fun next(request: Int): Piece? {
        val piece = onThread(request) {
            val (samples, computing) = measureTimedValue { Native.next(tts) }
            if (samples == null) {
                lastError().let { if (it.isNotEmpty()) throw KittenException.Engine(it) }
                return@onThread null
            }
            accelerator = acceleratorOf(Native.getAccelerator(tts))
            Piece(samples, computing, accelerator)
        }
        if (piece == null) end(request)
        return piece
    }

    /** Ends a request, if it is still the newest: [next] then returns null, also a call that is waiting. */
    fun end(request: Int) {
        val old = synchronized(lock) {
            if (request != newest) return
            over = true
            takeWaiting()
        }
        old?.resume(null)
    }

    /** Ends everything and returns at once. The memory is freed after the running native call. */
    fun close() {
        val old = synchronized(lock) {
            if (closed) return
            closed = true
            thread.execute { Native.free(tts) }
            thread.shutdown() // still runs what was queued
            takeWaiting()
        }
        old?.resumeWithException(KittenException.Closed())
    }

    /** Under the lock. */
    private fun takeWaiting() = waiting.also { waiting = null }

    /** Runs [work] on the thread and waits for it, until the request ends. */
    private suspend fun onThread(request: Int, work: () -> Piece?): Piece? = suspendCancellableCoroutine { call ->
        val refusal = synchronized(lock) {
            when {
                closed -> Result.failure(KittenException.Closed())
                request != newest -> Result.failure(KittenException.Interrupted())
                over -> Result.success(null)
                else -> {
                    check(waiting == null) { "two calls at once for one request" }
                    waiting = call
                    thread.execute { answer(call, work) } // under the lock, so never after `close`
                    null
                }
            }
        }
        // Runs at once if the call has been cancelled by now.
        if (refusal == null) call.invokeOnCancellation { end(request) } else call.resumeWith(refusal)
    }

    /** On the thread. The memory is there while somebody waits: [close] takes that call as it queues the freeing. */
    private fun answer(call: CancellableContinuation<Piece?>, work: () -> Piece?) {
        if (synchronized(lock) { waiting !== call }) return
        val result = runCatching(work)
        synchronized(lock) {
            if (waiting !== call) return
            waiting = null
            if (result.isFailure) over = true
        }
        call.resumeWith(result)
    }

    companion object {
        /** Cancelling returns at once. What has been opened by then is freed. */
        suspend fun open(
            files: KittenModelFiles, threads: Int, precision: Precision, accelerator: Accelerator,
        ): Engine {
            val thread = Executors.newSingleThreadExecutor { work ->
                Thread({
                    Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY) // someone is waiting to hear it
                    work.run()
                }, "kitten-oxide")
            }
            return suspendCancellableCoroutine { call ->
                thread.execute {
                    runCatching {
                        if (!call.isActive) throw CancellationException()
                        load(files, threads, precision, accelerator, thread)
                    }.onSuccess { engine ->
                        call.resume(engine) { _, unused, _ -> unused.close() }
                    }.onFailure {
                        thread.shutdown()
                        call.resumeWithException(it)
                    }
                }
            }
        }

        private fun load(
            files: KittenModelFiles, threads: Int, precision: Precision, wanted: Accelerator, thread: ExecutorService,
        ): Engine {
            if (!Native.loaded) throw KittenException.UnsupportedDevice()
            files.check()
            // More than 64 would be an error.
            val tts = Native.open(files.path.path.toByteArray(), threads.coerceIn(1, 64))
            if (tts == 0L) throw KittenException.ModelDamaged(files.withoutFolder(lastError()))
            try {
                val voices = generateSequence(0) { it + 1 }.map { Native.voiceName(tts, it) }
                    .takeWhile { it != null }.map { it!!.decodeToString() }.toList()
                if (Native.setPrecision(tts, precision.native) < 0) throw KittenException.Engine(lastError())
                if (wanted == Accelerator.CPU) return Engine(tts, voices, wanted, null, thread)
                val inUse = acceleratorOf(Native.setAccelerator(tts, wanted.native))
                val problem = if (inUse == wanted) null else lastError()
                return Engine(tts, voices, inUse, problem, thread)
            } catch (e: Throwable) {
                Native.free(tts)
                throw e
            }
        }
    }
}

/** The library keeps its last error per thread, so this follows the call that failed. */
private fun lastError() = Native.lastError().decodeToString().removePrefix("kitten: ")

// As in kitten_tts.h.
private val Precision.native
    get() = when (this) {
        Precision.EXACT -> 0
        Precision.HALF_PRECISION -> 1
        Precision.FAST -> 2
    }

private val Accelerator.native
    get() = when (this) {
        Accelerator.CPU -> 0
        Accelerator.GPU -> 1
    }

private fun acceleratorOf(native: Int) = if (native == Accelerator.GPU.native) Accelerator.GPU else Accelerator.CPU
