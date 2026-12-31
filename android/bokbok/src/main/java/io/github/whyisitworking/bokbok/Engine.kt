package io.github.whyisitworking.bokbok

import android.os.Process
import kotlinx.coroutines.CancellableContinuation
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.coroutines.cancellation.CancellationException
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.time.Duration
import kotlin.time.measureTimedValue

/** A piece of speech, how long it took to compute, and what computed it. */
internal class Piece(val speech: SpeechPiece, val computing: Duration, val accelerator: Accelerator)

/** How to say a text. The [speed] is for [BokbokTts], the rest for [ChatterboxTts]. */
internal class Manner(
    val speed: Float = 1f, val sampling: ChatterboxSampling = ChatterboxSampling(), val seed: Long = 0,
)

/** What an [Engine] speaks with. Used on its thread only. */
internal interface SpeechModel {
    /** The one in use. */
    val accelerator: Accelerator

    /** Why the GPU is not in use although it was asked for. */
    val acceleratorProblem: String? get() = null

    fun start(text: String, voice: String?, manner: Manner)

    /** Adds the voice of a file, or replaces the one of that name. Returns the names of all voices, with this one last. */
    fun addVoice(file: File): List<String> = throw UnsupportedOperationException()

    /** Forgets a voice that was added, and returns the names of those that are left. */
    fun removeVoice(name: String): List<String> = throw UnsupportedOperationException()

    /** Null at the end. */
    fun next(): SpeechPiece?

    fun free()
}

/**
 * The native engine on a thread of its own, which makes every native call: they compute for long and cannot be
 * interrupted, so they must not hold up the shared threads of coroutines.
 *
 * It serves one request at a time, the newest. Whatever ends a request also answers the call that waits for it, at
 * once; when the thread gets there, it finds nobody waiting and drops the result.
 */
internal class Engine(
    private val model: SpeechModel,
    voices: List<String>,
    private val thread: ExecutorService,
    /** The library's spelling of a voice that somebody asks for, among all. Throws if there is none. */
    private val checkVoice: (String, List<String>) -> String = ::checkedVoice,
) {
    /** The first is the default. */
    @Volatile var voices = voices
        private set

    /** The one in use. If it may, the CPU takes over when the GPU fails. */
    @Volatile var accelerator = model.accelerator
        private set
    @Volatile var acceleratorProblem = model.acceleratorProblem
        private set

    /** One text to speak with [voice]. Aloud, if there is a [speech]. */
    class Request(val voice: String, val speech: Speech?) {
        /** Whether [endCurrent] ended it, or a change of its voice. Under the engine's lock. */
        var stopped = false
    }

    /** Guards what follows. Coroutines are resumed without it, since that may run their code. */
    private val lock = Any()
    private var closed = false

    var newest: Request? = null
        private set

    /** Whether the newest request is over: cancelled, ended, failed or read to the end. */
    private var over = true

    /** The call that waits for the thread. It always belongs to the newest request, which is not over. */
    private var waiting: CancellableContinuation<Piece?>? = null

    /** The speech of the newest request, until something ends that. Reading the request to its end does not. */
    private var unended: Speech? = null

    /** The request whose text the model has begun last. On the thread only. */
    private var started: Request? = null

    /** The speech of the newest request, if that is spoken aloud. It may have ended. */
    val speech get() = synchronized(lock) { newest?.speech }

    /**
     * Begins a text. Ends the request before, unless the voice or the speed is wrong.
     *
     * [Speech.end] is called at most once if something else ends the request: successfully by [endCurrent] or by a change
     * of its voice, otherwise by a newer request or by [close]. The caller then has to call [end], if this did not throw.
     */
    suspend fun begin(text: String, voice: String?, manner: Manner, speech: Speech? = null): Request {
        currentCoroutineContext().ensureActive()
        if (synchronized(lock) { closed }) throw BokbokException.Closed()
        if (manner.speed !in SPEEDS) throw BokbokException.SpeedOutOfRange(manner.speed)
        val request = Request(voice?.let { checkVoice(it, voices) } ?: voices.first(), speech)
        val old = synchronized(lock) {
            if (closed) throw BokbokException.Closed()
            takeOwner().also {
                newest = request
                over = false
                unended = speech
            }
        }
        old.tell(Result.failure(BokbokException.Replaced()))
        speech?.onChange()
        try {
            onThread(request) {
                // Again, since voices may have come or gone while this waited for the thread.
                model.start(text, voice?.let { checkVoice(it, voices) }, manner)
                started = request
                null
            }
        } catch (e: Throwable) {
            end(request)
            throw e
        }
        return request
    }

    /** Computes the next piece of a request, or returns null at the end. One call at a time. */
    suspend fun next(request: Request): Piece? {
        val piece = onThread(request) {
            val (speech, computing) = measureTimedValue { model.next() }
            if (speech == null) return@onThread null
            accelerator = model.accelerator
            acceleratorProblem = model.acceleratorProblem
            Piece(speech, computing, accelerator)
        }
        if (piece == null) synchronized(lock) { if (request === newest) over = true }
        return piece
    }

    /**
     * Ends a request, if it is still the newest: [next] then returns null, also a call that is waiting. [Speech.end]
     * is not called any more.
     */
    fun end(request: Request) {
        val owner = synchronized(lock) {
            if (request !== newest) return
            over = true
            takeOwner()
        }
        owner.waiting?.resume(null)
    }

    /** Ends the request of a speech in the same way. */
    fun end(speech: Speech) {
        synchronized(lock) { newest?.takeIf { it.speech === speech } }?.let { end(it) }
    }

    /**
     * Ends a request after [next] has returned null. Throws if that was not the end of the text, or if something else
     * has ended the request since then: a `CancellationException` after [endCurrent].
     */
    fun finish(request: Request) {
        synchronized(lock) {
            if (request.stopped) throw CancellationException("The speech was stopped.") // also if closed after that
            if (closed) throw BokbokException.Closed()
            if (request !== newest) throw BokbokException.Replaced()
        }
        end(request)
    }

    /** Ends the newest request, whichever it is. Its [next] returns null from now on, also after a newer request. */
    fun endCurrent() {
        val owner = synchronized(lock) {
            newest?.stopped = true
            over = true
            takeOwner()
        }
        owner.tell(Result.success(Unit))
    }

    /**
     * Adds the voice of a file. If it replaces one, the text that this one speaks ends as by [endCurrent]. A text that has
     * not begun yet gets the new voice.
     */
    suspend fun addVoice(file: File) = changeVoices {
        voices = model.addVoice(file)
        voices.last()
    }

    /** Removes a voice that was added. A text that it speaks ends as by [endCurrent]. */
    suspend fun removeVoice(name: String) = changeVoices {
        val known = checkVoice(name, voices)
        voices = model.removeVoice(known)
        known
    }

    /** Runs [change] on the thread, between two pieces. It returns the voice that is not the same any more. */
    private suspend fun changeVoices(change: () -> String): Unit = withContext(Dispatchers.Default) {
        suspendCancellableCoroutine { call ->
            val isClosed = synchronized(lock) {
                if (!closed) {
                    thread.execute {
                        if (call.isActive) call.resumeWith(runCatching { endSpeechWith(change()) })
                    }
                }
                closed
            }
            if (isClosed) call.resumeWithException(BokbokException.Closed())
        }
    }

    /**
     * On the thread, before the model is asked for more: it would say that the text is over, as at its real end. Not a
     * request that has not been [started], since that will find out about the voice itself.
     */
    private fun endSpeechWith(voice: String) {
        val owner = synchronized(lock) {
            val request = newest?.takeIf { it === started && isSameVoice(it.voice, voice) } ?: return
            request.stopped = true
            over = true
            takeOwner()
        }
        owner.tell(Result.success(Unit))
    }

    /** Ends everything and returns at once. The memory is freed after the running native call. */
    fun close() {
        val old = synchronized(lock) {
            if (closed) return
            closed = true
            thread.execute { model.free() }
            thread.shutdown() // still runs what was queued
            takeOwner()
        }
        old.tell(Result.failure(BokbokException.Closed()))
    }

    private class Owner(val waiting: CancellableContinuation<Piece?>?, val speech: Speech?) {
        fun tell(ending: Result<Unit>) {
            speech?.end(ending) // first, since it silences the sound
            waiting?.resumeWith(ending.map { null })
        }
    }

    /** Under the lock. What it returns is for use without it. */
    private fun takeOwner() = Owner(waiting, unended).also {
        waiting = null
        unended = null
    }

    /**
     * Runs [work] on the thread and waits for it, until the request ends. Comes back from another thread: a caller
     * whose dispatcher has none would go on where this is resumed, and could wait there for the engine for ever.
     */
    private suspend fun onThread(request: Request, work: () -> Piece?): Piece? = withContext(Dispatchers.Default) {
        suspendCancellableCoroutine { call ->
            val refusal = synchronized(lock) {
                when {
                    request.stopped -> Result.success(null)
                    closed -> Result.failure(BokbokException.Closed())
                    request !== newest -> Result.failure(BokbokException.Replaced())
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
        /**
         * Opens an engine with [load], which gets its thread and runs on it. Cancelling returns at once. What has been
         * opened by then is freed.
         */
        suspend fun open(load: (ExecutorService) -> Engine): Engine {
            val thread = Executors.newSingleThreadExecutor { work ->
                Thread({
                    Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY) // someone is waiting to hear it
                    work.run()
                }, "bokbok")
            }
            return suspendCancellableCoroutine { call ->
                thread.execute {
                    runCatching {
                        if (!call.isActive) throw CancellationException()
                        load(thread)
                    }.onSuccess { engine ->
                        call.resume(engine) { _, unused, _ -> unused.close() }
                    }.onFailure {
                        thread.shutdown()
                        call.resumeWithException(it)
                    }
                }
            }
        }
    }
}

/** What the models of the library have in common. The functions with `native` are the calls themselves. */
internal abstract class NativeModel(private val files: ModelFiles) : SpeechModel {
    /** The one that is being read. */
    private var sent = SentText("")

    protected abstract fun nativeStart(text: ByteArray, voice: ByteArray?, manner: Manner): Int
    protected abstract fun nativeNext(piece: Array<FloatArray?>): Int
    protected abstract fun nativeWordTexts(): ByteArray
    protected abstract fun nativeWordPlaces(): LongArray

    final override fun start(text: String, voice: String?, manner: Manner) {
        val sent = SentText(text)
        if (nativeStart(sent.utf8, voice?.toByteArray(), manner) < 0) {
            throw files.modelError(lastError(), Native.lastErrorKind())
        }
        this.sent = sent
    }

    final override fun next(): SpeechPiece? {
        val piece = arrayOfNulls<FloatArray>(1)
        val status = nativeNext(piece)
        if (status < 0) throw files.modelError(lastError(), Native.lastErrorKind())
        return if (status == 0) null else SpeechPiece(piece[0]!!, words())
    }

    /** Those of the latest piece. The library forgets them with the next one. */
    private fun words(): List<SpokenWord> {
        val texts = nativeWordTexts()
        val places = nativeWordPlaces()
        var from = 0
        return List(places.size / 4) { i ->
            var end = from
            while (texts[end] != 0.toByte()) end++
            val text = texts.decodeToString(from, end)
            from = end + 1
            val source = sent.source(places[4 * i].toInt(), places[4 * i + 1].toInt())
            SpokenWord(text, source, places[4 * i + 2], places[4 * i + 3])
        }
    }
}

private class BokbokNativeModel(
    private val tts: Long, files: ModelFiles, override val acceleratorProblem: String?,
) : NativeModel(files) {
    override val accelerator get() = acceleratorOf(Native.getAccelerator(tts))
    override fun nativeStart(text: ByteArray, voice: ByteArray?, manner: Manner) =
        Native.start(tts, text, voice, manner.speed)
    override fun nativeNext(piece: Array<FloatArray?>) = Native.next(tts, piece)
    override fun nativeWordTexts() = Native.wordTexts(tts)
    override fun nativeWordPlaces() = Native.wordPlaces(tts)
    override fun free() = Native.free(tts)
}

/** For [Engine.open]. */
internal fun loadBokbok(
    files: ModelFiles, threads: Int, precision: Precision, wanted: Accelerator, cpuFallback: Boolean,
    thread: ExecutorService,
): Engine {
    if (!Native.loaded) throw BokbokException.UnsupportedDevice()
    files.check()
    // More than 64 would be an error.
    val tts = Native.open(files.path.path.toByteArray(), threads.coerceIn(1, 64))
    if (tts == 0L) throw files.modelError(lastError(), Native.lastErrorKind())
    try {
        val voices = voiceNames { Native.voiceName(tts, it) }
        if (Native.setPrecision(tts, precision.native) < 0) throw BokbokException.Engine(lastError())
        Native.setCpuFallback(tts, cpuFallback)
        val inUse = Native.setAccelerator(tts, wanted.native)
        if (inUse < 0) throw files.modelError(lastError(), Native.lastErrorKind())
        val problem = if (acceleratorOf(inUse) == wanted) null else lastError()
        return Engine(BokbokNativeModel(tts, files, problem), voices, thread)
    } catch (e: Throwable) {
        Native.free(tts)
        throw e
    }
}

/** All that [name] gives before the first null. */
internal fun voiceNames(name: (Int) -> ByteArray?): List<String> =
    generateSequence(0) { it + 1 }.map(name).takeWhile { it != null }.map { it!!.decodeToString() }.toList()

/** The library keeps its last error per thread, so this follows the call that failed. */
internal fun lastError() = Native.lastError().decodeToString().removePrefix("bokbok: ")

/**
 * A voice or a mix of voices in the library's own spelling, so that it cannot disagree about them. It would find the
 * same mistakes, but only after the request before has ended.
 */
internal fun checkedVoice(voice: String, voices: List<String>): String {
    fun find(name: String) = voices.firstOrNull { it.equals(name, ignoreCase = true) }
    fun known(name: String) = find(name) ?: throw BokbokException.UnknownVoice(name)
    find(voice)?.let { return it }
    if (':' !in voice) return voice.split('+').joinToString("+") { known(it.trim()) }
    return voice.split('+').joinToString("+") { part ->
        val name = known(part.substringBefore(':').trim())
        val text = part.substringAfter(':', "").trim()
        val share = text.takeIf { it.all { c -> c in "0123456789." } }?.toDoubleOrNull()
        if (share == null || share !in 0.001..1000.0) throw BokbokException.UnknownVoice(voice)
        "$name:$share"
    }
}

// The numbers of bokbok.h, from here on. bokbok_jni.c compares them with it when it is compiled: change both.

// `BB_ERROR_…`.
internal const val ERROR_FILE = 2
internal const val ERROR_DAMAGED_FILE = 3
internal const val ERROR_RECORDING = 7
internal const val ERROR_ACCELERATOR = 8

/** `BB_SPEED_MIN` to `BB_SPEED_MAX`. */
private val SPEEDS = 0.7f..4f

private val Precision.native
    get() = when (this) {
        Precision.EXACT -> 0
        Precision.HALF_PRECISION -> 1
        Precision.FAST -> 2
    }

internal val Accelerator.native
    get() = when (this) {
        Accelerator.CPU -> 0
        Accelerator.GPU -> 1
    }

internal fun acceleratorOf(native: Int) = if (native == Accelerator.GPU.native) Accelerator.GPU else Accelerator.CPU

/** As the library compares names: it ignores the case of A to Z only. */
private fun isSameVoice(a: String, b: String) = a.length == b.length &&
    a.indices.all { a[it] == b[it] || (a[it].code < 128 && b[it].code < 128 && a[it].equals(b[it], ignoreCase = true)) }
