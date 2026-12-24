package io.github.whyisitworking.kittenoxide

import android.content.Context
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import kotlin.coroutines.cancellation.CancellationException
import kotlin.time.Duration
import kotlin.time.TimeSource

/** The trade between speed and fidelity. Minor versions may add some, so a `when` needs an `else`. */
public enum class Precision {
    /** Everything in 32-bit floating point. */
    EXACT,

    /** The heaviest part in 16-bit floating point, if the processor supports it. */
    HALF_PRECISION,

    /** The fastest that the processor supports. Changes the sound a little. */
    FAST,
}

/** What does the heaviest part of the work. Minor versions may add some, so a `when` needs an `else`. */
public enum class Accelerator {
    /** Works everywhere. */
    CPU,

    /**
     * The graphics processor, through Vulkan. Faster on some phones, but takes more memory: with nano and
     * [Precision.FAST], 183 MB at the peak instead of 150 MB. In that mode it also computes the text model for longer
     * texts. [KittenModel.MINI] and [KittenModel.KOKORO] need it to be fast enough. If it fails, the CPU takes over.
     */
    GPU,
}

/**
 * Turns English text into speech, on the device.
 *
 * ```
 * val tts = KittenTts.open(context, KittenModelFiles(File("/some/folder/nano")))
 * tts.speak("Hello there.")
 * tts.close()
 * ```
 *
 * It says one text at a time: a new one ends the current one. To speak two at once, open two. All functions can be
 * called from any thread, also from the main one.
 */
public class KittenTts internal constructor(
    internal val engine: Engine, private val makeOutput: () -> AudioOutput,
) : AutoCloseable {
    /** The names of the voices. The first is the default. */
    public val voices: List<String> get() = engine.voices

    /**
     * What is in use now. Turns into [Accelerator.CPU] if the GPU fails on the way. If only a single piece is too long
     * for the GPU, the CPU does that one, and this still says [Accelerator.GPU].
     */
    public val accelerator: Accelerator get() = engine.accelerator

    /** Why the GPU could not be used when opening, or null if it could or was not asked for. */
    public val acceleratorProblem: String? get() = engine.acceleratorProblem

    /**
     * Speaks a text of any length aloud, and returns when the last of it has been heard, or after [stop].
     *
     * Cancelling silences it at once. So does an incoming call, another app that takes the sound, or unplugged
     * headphones, which throws [KittenException.Interrupted]; the speech does not resume by itself. In the background
     * it goes on only if the app has a foreground service for media playback.
     *
     * When it returns or throws, it has given the audio focus back.
     *
     * Throws [KittenException.UnknownVoice] and [KittenException.SpeedOutOfRange], which do not end the current speech;
     * [KittenException.Interrupted], also when the system refuses the audio focus, for example during a call;
     * [KittenException.Replaced] when a newer text takes over; [KittenException.AudioOutput] when the sound cannot be
     * played; [KittenException.Closed] after [close]; [KittenException.ModelDamaged] when the model makes no valid
     * sound; [KittenException.Engine] when the engine fails otherwise, for example for lack of memory.
     *
     * @param text What to say. If there is nothing to say, this returns without an error.
     * @param voice One of [voices], in upper or lower case, or null for the first.
     * @param speed 0.7 to 4. 1 is normal. Below 0.7, the voices would not pronounce clearly.
     * @param onWord Is called when a word begins to be heard, by the clock of the sound output: for each word once, in
     * order, and for all of them before this returns. None comes after the speech has ended in another way, such as
     * [stop]; only a call that is just beginning or running on another thread then still finishes, and this waits for
     * it. A word too long for one piece comes once for each of its parts.
     *
     * It runs where the calling coroutine does: with `viewModelScope` or `lifecycleScope` on the main thread, so it can
     * change what is on the screen. For a caller without a thread of its own, as on `Dispatchers.Unconfined`, that is a
     * background thread. The sound does not wait for it, but the next words do, and so does the end of this call. What
     * it throws ends the speech, and [speak] throws it.
     * @return How long it was and how fast it was computed.
     */
    public suspend fun speak(
        text: String, voice: String? = null, speed: Float = 1f, onWord: ((SpokenWord) -> Unit)? = null,
    ): SpeechResult = coroutineScope {
        val called = TimeSource.Monotonic.markNow()
        val speech = Speech(makeOutput())
        // Runs within the call that cancels, even if the thread of this coroutine is busy. Undispatched, so that it has
        // begun, and will end the speech, whatever happens next.
        val cancelling = launch(Dispatchers.Unconfined, CoroutineStart.UNDISPATCHED) {
            try {
                awaitCancellation()
            } finally {
                speech.end(Result.failure(CancellationException("The speech was cancelled.")))
            }
        }
        val request = engine.begin(text, voice, speed, speech::end)
        val words = onWord?.let { Words(speech, it) { engine.end(request) } }
        val reporting = words?.let { launch { it.report() } }
        var samples = 0L
        var computing = Duration.ZERO
        var firstAudio: Duration? = null
        var accelerator: Accelerator? = null
        try {
            // Not on the caller's thread, which `onWord` or something else may keep busy: the sound has to go on.
            withContext(Dispatchers.Default) {
                try {
                    while (true) {
                        val piece = engine.next(request) ?: break
                        if (firstAudio == null) {
                            speech.start { engine.end(request) }
                            firstAudio = called.elapsedNow()
                        }
                        samples += piece.speech.samples.size
                        computing += piece.computing
                        accelerator =
                            piece.accelerator.takeIf { accelerator == null || accelerator == it } ?: Accelerator.CPU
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
        SpeechResult(
            audio = duration(samples), computing, firstAudio ?: Duration.ZERO,
            accelerator ?: Accelerator.CPU,
        )
    }

    /**
     * Writes a text of any length to a WAV file, 24 kHz mono with 16 bits, and returns when the file is complete. Plays
     * nothing, and does not touch the audio focus.
     *
     * It takes the engine's turn like [speak] and [stream]: it ends the current speech, and a newer text ends it.
     *
     * The file appears only when it is complete, and then replaces the one that was there. If this throws, also after
     * [stop], nothing has changed. Until then, the speech is in a temporary file in the same folder, whose name begins
     * with `kitten-oxide-` and ends with `.part`. It stays there only if the app is killed.
     *
     * Throws `CancellationException` after [stop], since the file is not there then, and when cancelled;
     * [KittenException.UnknownVoice] and [KittenException.SpeedOutOfRange], which do not end the current speech;
     * [KittenException.Storage] when the file cannot be written, or would be larger than the 4 GB that the format can
     * hold, about 24 hours; [KittenException.Replaced] when a newer text takes over; [KittenException.Closed] after
     * [close]; [KittenException.ModelDamaged] when the model makes no valid sound; [KittenException.Engine] when the
     * engine fails otherwise, for example for lack of memory.
     *
     * @param text What to say. If there is nothing to say, the file has no samples, or silence.
     * @param file The file to write. Its folder has to exist.
     * @param voice One of [voices], in upper or lower case, or null for the first.
     * @param speed 0.7 to 4. 1 is normal. Below 0.7, the voices would not pronounce clearly.
     * @return How long it is and how fast it was computed.
     */
    public suspend fun save(text: String, file: File, voice: String? = null, speed: Float = 1f): SpeechResult {
        val called = TimeSource.Monotonic.markNow()
        var result: SpeechResult? = null
        try {
            withContext(Dispatchers.IO) {
                val request = engine.begin(text, voice, speed)
                try {
                    WavFile(file).use { wav ->
                        var samples = 0L
                        var computing = Duration.ZERO
                        var firstAudio: Duration? = null
                        var accelerator: Accelerator? = null
                        while (true) {
                            val piece = engine.next(request) ?: break
                            if (firstAudio == null) firstAudio = called.elapsedNow()
                            samples += piece.speech.samples.size
                            computing += piece.computing
                            accelerator =
                                piece.accelerator.takeIf { accelerator == null || accelerator == it } ?: Accelerator.CPU
                            wav.write(piece.speech.samples)
                        }
                        wav.finish()
                        ensureActive()
                        engine.finish(request) // nothing can end it any more
                        wav.moveToTarget()
                        result = SpeechResult(
                            audio = duration(samples), computing, firstAudio ?: Duration.ZERO,
                            accelerator ?: Accelerator.CPU,
                        )
                    }
                } catch (e: IOException) {
                    throw KittenException.Storage(e.toString(), e)
                } finally {
                    engine.end(request)
                }
            }
        } catch (e: CancellationException) {
            // If cancelled on the way back, the file is there already, so this has not failed.
            if (result == null) throw e
        }
        return result!!
    }

    /**
     * Ends the current speech and silences it at once: [speak] returns, an open [stream] ends without an error, and
     * [save] throws `CancellationException`, since there is no file then. A call of `onWord` that is just beginning or
     * running on another thread can still finish.
     */
    public fun stop() {
        engine.endCurrent()
    }

    /**
     * Speaks a text of any length, piece by piece: 24 kHz mono samples in -1 to 1, and the words in them. A piece
     * usually lasts up to 20 seconds, and is computed when the collector is done with the one before. Played one right
     * after another, the pieces are the whole speech.
     *
     * The speech begins when the flow is collected, and anew each time. Collecting is also what throws:
     * [KittenException.UnknownVoice] and [KittenException.SpeedOutOfRange], which do not end the current speech;
     * [KittenException.Replaced] when a newer text takes over; [KittenException.Closed] after [close];
     * [KittenException.ModelDamaged] when the model makes no valid sound; [KittenException.Engine] when the engine
     * fails otherwise, for example for lack of memory.
     *
     * @param text What to say. Text with nothing to say gives no pieces, or silence.
     * @param voice One of [voices], in upper or lower case, or null for the first.
     * @param speed 0.7 to 4. 1 is normal. Below 0.7, the voices would not pronounce clearly.
     */
    public fun stream(text: String, voice: String? = null, speed: Float = 1f): Flow<SpeechPiece> = flow {
        val request = engine.begin(text, voice, speed)
        try {
            while (true) emit((engine.next(request) ?: break).speech)
        } finally {
            engine.end(request)
        }
    }

    /**
     * Ends the current speech and frees the memory. Returns at once: a piece that is being computed finishes in the
     * background. Without this, the memory is never freed.
     */
    override fun close() {
        engine.close()
    }

    public companion object {
        /** Samples per second. The sound is mono. */
        public const val SAMPLE_RATE: Int = 24_000

        /** Whether the engine runs on this device, which has to be 64-bit Arm. If not, [open] throws. */
        public val isSupported: Boolean get() = Native.loaded

        /**
         * The licences of the library and of what it is made from. An app has to show them, for example on a screen of
         * its settings.
         */
        public fun licences(context: Context): String =
            context.resources.openRawResource(R.raw.kitten_oxide_licences).use { it.readBytes().decodeToString() }

        /**
         * Opens a model. Throws [KittenException.UnsupportedDevice], [KittenException.ModelMissing],
         * [KittenException.ModelDamaged], or [KittenException.Engine] if the system lacks something, such as memory.
         * The files are probably good then.
         *
         * Call it directly, from any thread: it does not block. Inside `withContext`, cancelling at the last moment
         * could lose an engine that has just been opened, and its memory with it.
         *
         * @param context Any context of the app.
         * @param files Where the model is.
         * @param threads How many threads compute, 1 to 64. As many as there are fast cores is best, usually two.
         * @param precision The trade between speed and fidelity.
         * @param accelerator What does the heaviest part of the work. Preparing the GPU takes some tenths of a second.
         * If it cannot be used, the CPU is, and [acceleratorProblem] says why.
         * @param managesAudioFocus Whether [speak] requests the audio focus, which lowers the sound of other apps, and
         * gives it back at the end. Turn it off if the app does this itself, for example because it also plays music.
         */
        public suspend fun open(
            context: Context,
            files: KittenModelFiles,
            threads: Int = 2,
            precision: Precision = Precision.EXACT,
            accelerator: Accelerator = Accelerator.CPU,
            managesAudioFocus: Boolean = true,
        ): KittenTts {
            val app = context.applicationContext // so that no activity is kept
            return KittenTts(Engine.open(files, threads, precision, accelerator)) { Player(app, managesAudioFocus) }
        }
    }
}

/**
 * What [KittenTts.speak] or [KittenTts.save] did.
 *
 * @property audio The length of the speech. After [KittenTts.stop], of the part that was ready to be played.
 * @property computing How long it took to compute.
 * @property firstAudio The time from the call until the first sound was ready to be played. For [KittenTts.save], until
 * the first piece was computed.
 * @property accelerator What did the pieces. [Accelerator.CPU] if it had to take over from the GPU, or if there was
 * nothing to say. Like [KittenTts.accelerator], it does not tell of a piece that was too long for the GPU.
 */
@ConsistentCopyVisibility
public data class SpeechResult internal constructor(
    val audio: Duration, val computing: Duration, val firstAudio: Duration, val accelerator: Accelerator,
)

/** A running `speak`: its output, and how it ended. The first ending counts, and stops the output. */
private class Speech(val output: AudioOutput) {
    private var ending: Result<Unit>? = null
    private var started = false

    val hasEnded get() = synchronized(this) { ending != null }

    /** [onInterruption] is called when the system stops the sound, after the speech has ended. */
    suspend fun start(onInterruption: () -> Unit) {
        started = true
        try {
            output.start {
                end(Result.failure(KittenException.Interrupted()))
                onInterruption()
            }
        } catch (e: KittenException) {
            throw e
        } catch (e: Exception) {
            throw KittenException.AudioOutput(e.message ?: e.toString(), e)
        }
    }

    suspend fun finish() {
        if (started) output.finish()
    }

    /** Returns the ending that counts. */
    fun end(new: Result<Unit>): Result<Unit> {
        synchronized(this) {
            ending?.let { return it }
            ending = new
        }
        output.stop()
        return new
    }
}

/** Calls [onWord] for the words of a speech, each when it begins to be heard, in the coroutine that calls [report]. */
private class Words(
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
