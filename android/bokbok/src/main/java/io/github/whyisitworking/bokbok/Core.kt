package io.github.whyisitworking.bokbok

import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import kotlin.coroutines.cancellation.CancellationException
import kotlin.time.Duration
import kotlin.time.TimeSource

/** What [BokbokTts] and [ChatterboxTts] do in the same way. They say what each function promises. */
internal class Core(
    val engine: Engine, private val interruptions: InterruptionBehavior, private val makeOutput: () -> AudioOutput,
) {
    private val latestState = MutableStateFlow(SpeechState.IDLE)

    val state: StateFlow<SpeechState> = latestState.asStateFlow()

    /**
     * Not under a lock, since setting it may run the app's code. Whoever was overtaken by another thread and has just
     * set an old state sees that here, and sets the new one. If the other one was faster, the old state is not set.
     */
    private fun updateState() {
        do {
            val before = latestState.value
            val state = engine.speech?.state ?: SpeechState.IDLE
            latestState.compareAndSet(before, state)
        } while (state != (engine.speech?.state ?: SpeechState.IDLE))
    }

    suspend fun speak(
        text: String, voice: String?, manner: Manner, onWord: ((SpokenWord) -> Unit)?,
    ): SpeechResult = coroutineScope {
        val tally = Tally()
        val speech = Speech(makeOutput(), interruptions, ::updateState, engine::end)
        // Runs within the call that cancels, even if the thread of this coroutine is busy. Undispatched, so that it has
        // begun, and will end the speech, whatever happens next.
        val cancelling = launch(Dispatchers.Unconfined, CoroutineStart.UNDISPATCHED) {
            try {
                awaitCancellation()
            } finally {
                speech.end(Result.failure(CancellationException("The speech was cancelled.")))
                updateState() // if the output has ended the speech, that may still be on its way
            }
        }
        val request = try {
            engine.begin(text, voice, manner, speech)
        } catch (e: Throwable) {
            speech.end(Result.failure(e))
            withContext(NonCancellable + Dispatchers.Default) { speech.finish() } // `resume` may have the focus
            throw e
        }
        val words = onWord?.let { Words(speech, it) { engine.end(request) } }
        val reporting = words?.let { launch { it.report() } }
        try {
            // Not on the caller's thread, which `onWord` or something else may keep busy: the sound has to go on.
            withContext(Dispatchers.Default) {
                try {
                    while (true) {
                        val piece = engine.next(request) ?: break
                        if (tally.isEmpty) speech.start()
                        tally.add(piece)
                        words?.add(piece.speech.words) // first, since the output may be full for long
                        speech.output.enqueue(piece.speech.samples)
                    }
                } catch (e: Throwable) {
                    speech.end(Result.failure(e))
                }
                // Waits for the sound, or only until the output is free again if something has ended the speech.
                withContext(NonCancellable) { speech.finish() }
            }
        } catch (e: CancellationException) { // on the way there or back
            speech.end(Result.failure(e))
        }
        words?.close()
        withContext(NonCancellable) { reporting?.join() }
        engine.end(request)
        val ending = speech.end(Result.success(Unit)) // without effect if something has ended it before
        cancelling.cancel()
        words?.failure?.let { throw it } // also if `onWord` has called `stop` before
        ending.getOrThrow()
        tally.result()
    }

    fun pause() {
        engine.speech?.pause()
    }

    suspend fun resume(): Boolean = engine.speech?.resume() ?: false

    suspend fun save(text: String, file: File, voice: String?, manner: Manner): SpeechResult {
        val tally = Tally()
        val request = engine.begin(text, voice, manner) // before another thread, so that calls keep their order
        var result: SpeechResult? = null
        try {
            withContext(Dispatchers.IO) {
                WavFile(file).use { wav ->
                    while (true) {
                        val piece = engine.next(request) ?: break
                        tally.add(piece)
                        wav.write(piece.speech.samples)
                    }
                    wav.finish()
                    ensureActive()
                    engine.finish(request) // nothing can end it any more
                    wav.moveToTarget()
                    result = tally.result()
                }
            }
        } catch (e: IOException) {
            throw BokbokException.Storage(e.toString(), e)
        } catch (e: CancellationException) {
            // If cancelled on the way back, the file is there already, so this has not failed.
            if (result == null) throw e
        } finally {
            engine.end(request)
        }
        return result!!
    }

    fun stream(text: String, voice: String?, manner: Manner): Flow<SpeechPiece> = flow {
        val request = engine.begin(text, voice, manner)
        try {
            while (true) emit((engine.next(request) ?: break).speech)
        } finally {
            engine.end(request)
        }
    }
}

/** Adds up the pieces of a speech for its [SpeechResult]. To be made when the call begins. */
private class Tally {
    private val called = TimeSource.Monotonic.markNow()
    private var samples = 0L
    private var computing = Duration.ZERO
    private var firstAudio: Duration? = null
    private var accelerator: Accelerator? = null

    val isEmpty get() = firstAudio == null

    /** To be called as soon as the piece can be played. */
    fun add(piece: Piece) {
        if (firstAudio == null) firstAudio = called.elapsedNow()
        samples += piece.speech.samples.size
        computing += piece.computing
        accelerator = piece.accelerator.takeIf { accelerator == null || accelerator == it } ?: Accelerator.CPU
    }

    fun result() =
        SpeechResult(duration(samples), computing, firstAudio ?: Duration.ZERO, accelerator ?: Accelerator.CPU)
}
