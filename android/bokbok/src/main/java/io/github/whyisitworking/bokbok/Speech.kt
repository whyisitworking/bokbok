package io.github.whyisitworking.bokbok

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext
import kotlin.coroutines.EmptyCoroutineContext

/** What becomes of a text spoken with [BokbokTts.speak]. Minor versions may add some, so a `when` needs an `else`. */
public enum class SpeechState {
    /** Nothing is spoken aloud. [BokbokTts.stream] and [BokbokTts.save] do not count. */
    IDLE,

    /** Also while the first piece is still being computed. */
    SPEAKING,

    /** By [BokbokTts.pause], or by the system with [InterruptionBehavior.PAUSE]. [BokbokTts.resume] goes on. */
    PAUSED,
}

/**
 * What an incoming call, another app that takes the sound, unplugged headphones or a sound output that stops working do
 * to [BokbokTts.speak]. If the app manages the audio focus itself, as [BokbokTts.open] lets it, only the last of these
 * does anything.
 *
 * Minor versions may add some, so a `when` needs an `else`.
 */
public enum class InterruptionBehavior {
    /** End the speech: [BokbokTts.speak] throws [BokbokException.Interrupted]. */
    STOP,

    /**
     * The same as [BokbokTts.pause]. The app sees it in [BokbokTts.state], and nothing resumes by itself. Only if the
     * sound output fails again before half a second was played, [BokbokTts.speak] throws [BokbokException.AudioOutput].
     */
    PAUSE,
}

/**
 * A running `speak`: its output, whether it is paused, and how it ended. The first ending counts, and stops the output.
 *
 * [onChange] is called after [state] may have changed, never under a lock, nor on the output's thread. [onFailure] is
 * called when the output has ended the speech.
 */
internal class Speech(
    val output: AudioOutput, private val interruptions: InterruptionBehavior, val onChange: () -> Unit,
    private val onFailure: (Speech) -> Unit,
) {
    // These change under the lock. The output is paused and resumed under it too, so that it gets the same order.
    private var ending: Result<Unit>? = null
    private val paused = MutableStateFlow(false)

    /** How often it has been paused. So a [resume] finds out that a newer pause has overtaken it. */
    private var pauses = 0

    private var started = false

    init {
        output.onInterruption = ::interrupted // also before `start`, since `resume` can take the focus by then
    }

    val hasEnded get() = synchronized(this) { ending != null }
    val isPaused get() = paused.value

    val state
        get() = synchronized(this) {
            if (ending != null) SpeechState.IDLE else if (isPaused) SpeechState.PAUSED else SpeechState.SPEAKING
        }

    suspend fun start() {
        started = true
        try {
            output.start()
        } catch (e: BokbokException) {
            if (e !is BokbokException.Interrupted || interruptions != InterruptionBehavior.PAUSE) throw e
            pause()
        } catch (e: Exception) {
            throw outputError(e)
        }
    }

    /** Returns when all has been heard, or the speech has ended. By then the audio focus is free again. */
    suspend fun finish() {
        if (!started) output.stop() // nothing comes any more
        output.finish()
    }

    fun pause() {
        if (hold()) onChange()
    }

    /** Returns whether it is paused now. */
    private fun hold(): Boolean = synchronized(this) {
        if (ending != null) return false
        pauses++
        paused.value = true
        output.pause()
        true
    }

    suspend fun resume(): Boolean {
        val answer = CompletableDeferred<Boolean>()
        synchronized(this) {
            if (!isPaused) return false
            val before = pauses
            output.resume { result -> resumed(result, before, answer) }
        }
        // Comes back from a thread of its own, as in `Words.report`.
        return withContext(Dispatchers.Default) { answer.await() }
    }

    /** On the output's thread, or at once. */
    private fun resumed(result: Result<Boolean>, pausesBefore: Int, answer: CompletableDeferred<Boolean>) {
        result.onFailure { fail(outputError(it)) }
        val goesOn = synchronized(this) {
            val isPlaying = result.getOrDefault(false)
            (isPlaying && ending == null && pauses == pausesBefore).also { if (it) paused.value = false }
        }
        elsewhere {
            onChange()
            answer.complete(goesOn)
        }
    }

    /** Returns when it goes on, or has ended. */
    suspend fun waitWhilePaused() {
        paused.first { !it }
    }

    /** On the output's thread. */
    private fun interrupted(error: Exception?) {
        if (error != null) {
            fail(outputError(error))
        } else if (interruptions == InterruptionBehavior.PAUSE) {
            if (hold()) elsewhere(onChange)
        } else {
            fail(BokbokException.Interrupted())
        }
    }

    /** On the output's thread, or at once. */
    private fun fail(error: BokbokException) {
        if (setEnding(Result.failure(error)) == null) elsewhere(onChange)
        onFailure(this)
    }

    /** Not on the output's thread: whoever watches the state may do so there, and then wait for the output. */
    private fun elsewhere(work: () -> Unit) = Dispatchers.Default.dispatch(EmptyCoroutineContext, Runnable(work))

    private fun outputError(e: Throwable) = BokbokException.AudioOutput(e.message ?: e.toString(), e)

    /** Returns the ending that counts. */
    fun end(new: Result<Unit>): Result<Unit> {
        setEnding(new)?.let { return it }
        onChange()
        return new
    }

    /** Returns the earlier ending, if there is one. Otherwise the output stops. */
    private fun setEnding(new: Result<Unit>): Result<Unit>? {
        synchronized(this) {
            ending?.let { return it }
            ending = new
            paused.value = false
        }
        output.stop()
        return null
    }
}

/** Calls [onWord] for the words of a speech, each when it begins to be heard, in the coroutine that calls [report]. */
internal class Words(
    private val speech: Speech, private val onWord: (SpokenWord) -> Unit, private val onFailure: () -> Unit,
) {
    private val coming = Channel<SpokenWord>(Channel.UNLIMITED)

    /** What [onWord] has thrown. For use after [report] has ended. */
    var failure: Throwable? = null
        private set

    fun add(words: List<SpokenWord>) = words.forEach { coming.trySend(it) }

    /** There are no more than these. */
    fun close() {
        coming.close()
    }

    /** Returns after the last word, or after the first that came too late for the speech. */
    suspend fun report() {
        for (word in coming) {
            // Comes back from a thread of its own: a dispatcher that has none would go on where the output resumes
            // this, and that thread has to keep the sound going.
            withContext(Dispatchers.Default) { speech.output.waitUntilHeard(word.firstSample) }
            // Also if it was paused on the way back from there.
            while (speech.isPaused) withContext(Dispatchers.Default) { speech.waitWhilePaused() }
            if (speech.hasEnded) return
            try {
                onWord(word)
            } catch (e: Throwable) {
                failure = e
                speech.end(Result.failure(e))
                return onFailure()
            }
        }
    }
}
