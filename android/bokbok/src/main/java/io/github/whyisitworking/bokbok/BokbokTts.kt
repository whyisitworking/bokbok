package io.github.whyisitworking.bokbok

import android.content.Context
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow
import java.io.File
import kotlin.time.Duration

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
     * texts. [BokbokModel.MINI] and [BokbokModel.KOKORO] need it to be fast enough. If it fails, the CPU
     * takes over only if you allow it, with `cpuFallback`.
     */
    GPU,
}

/**
 * Turns English text into speech, on the device.
 *
 * ```
 * val tts = BokbokTts.open(context, BokbokModelFiles(File("/some/folder/nano")))
 * tts.speak("Hello there.")
 * tts.close()
 * ```
 *
 * It says one text at a time: a new one ends the current one. To speak two at once, open two. All functions can be
 * called from any thread, also from the main one.
 */
public class BokbokTts internal constructor(
    internal val engine: Engine, interruptions: InterruptionBehavior = InterruptionBehavior.STOP,
    makeOutput: () -> AudioOutput,
) : AutoCloseable {
    private val core = Core(engine, interruptions, makeOutput)

    /** The names of the voices. The first is the default. */
    public val voices: List<String> get() = engine.voices

    /**
     * What is in use now. With `cpuFallback`, it turns into [Accelerator.CPU] if the GPU fails on the way. If only a
     * single piece is too long for the GPU, the CPU then does that one, and this still says [Accelerator.GPU].
     */
    public val accelerator: Accelerator get() = engine.accelerator

    /** With `cpuFallback`: why the GPU could not be used when opening, or null if it could or was not asked for. */
    public val acceleratorProblem: String? get() = engine.acceleratorProblem

    /**
     * What [speak] is doing, for example for a button that pauses and resumes. The system can pause a speech too, with
     * [InterruptionBehavior.PAUSE].
     */
    public val state: StateFlow<SpeechState> get() = core.state

    /**
     * Speaks a text of any length aloud, and returns when the last of it has been heard, or after [stop]. While it is
     * paused, it waits.
     *
     * Cancelling silences it at once. So does an incoming call, another app that takes the sound, or unplugged
     * headphones, which throws [BokbokException.Interrupted], or pauses with [InterruptionBehavior.PAUSE]; the speech
     * does not resume by itself. If the app manages the audio focus itself (see [open]), they do nothing. In the
     * background it goes on only if the app has a foreground service for media playback.
     *
     * When it returns or throws, it has given the audio focus back.
     *
     * Throws [BokbokException.UnknownVoice] and [BokbokException.SpeedOutOfRange], which do not end the current speech;
     * [BokbokException.Interrupted], also when the system refuses the audio focus, for example during a call, but not
     * with [InterruptionBehavior.PAUSE]; [BokbokException.Replaced] when a newer text takes over;
     * [BokbokException.AudioOutput] when the sound cannot be played; [BokbokException.Closed] after [close];
     * [BokbokException.ModelDamaged] when the model makes no valid sound; [BokbokException.Engine] when the engine
     * fails otherwise, for example for lack of memory.
     *
     * @param text What to say. If there is nothing to say, this returns without an error.
     * @param voice One of [voices], in upper or lower case, or null for the first. Or a mix: `"otis+eleanor"` in equal
     * parts, or `"otis:70+eleanor:30"` with a proportion from 0.001 to 1000 for each.
     * @param speed 0.7 to 4. 1 is normal. Below 0.7, the voices would not pronounce clearly.
     * @param onWord Is called when a word begins to be heard, by the clock of the sound output: for each word once, in
     * order, and for all of them before this returns. None comes during a pause, or after the speech has ended in
     * another way, such as [stop]; only a call that is just beginning or running on another thread then still finishes,
     * and this waits for it. A word too long for one piece comes once for each of its parts.
     *
     * It runs where the calling coroutine does: with `viewModelScope` or `lifecycleScope` on the main thread, so it can
     * change what is on the screen. For a caller without a thread of its own, as on `Dispatchers.Unconfined`, that is a
     * background thread. The sound does not wait for it, but the next words do, and so does the end of this call. What
     * it throws ends the speech, and [speak] throws it.
     * @return How long it was and how fast it was computed.
     */
    public suspend fun speak(
        text: String, voice: String? = null, speed: Float = 1f, onWord: ((SpokenWord) -> Unit)? = null,
    ): SpeechResult = core.speak(text, voice, Manner(speed), onWord)

    /**
     * Silences [speak] at once, which then waits. Has no effect if nothing is spoken aloud, or if it is paused already.
     * [stream] and [save] go on.
     *
     * Before the first sound, while the model computes, it holds too: nothing is heard until [resume]. A newer text is
     * not paused.
     *
     * A pause can last as long as the app runs. It gives the audio focus back, so that the music of other apps returns
     * to normal. A call of `onWord` that is just beginning or running on another thread can still finish.
     */
    public fun pause() {
        core.pause()
    }

    /**
     * Goes on where the voice stopped. Up to a fifth of a second may be heard again, or up to two seconds after
     * headphones were unplugged. Requests the audio focus again, also before the first sound.
     *
     * If the output cannot be used any more, [speak] throws [BokbokException.AudioOutput].
     *
     * @return Whether it speaks again. False if nothing was paused, or if something has paused or ended it meanwhile.
     * Also if the system refuses the audio focus now, for example during a call, or in the background without a
     * foreground service: then it stays paused, and the app can try again.
     */
    public suspend fun resume(): Boolean = core.resume()

    /**
     * Writes a text of any length to a WAV file, 24 kHz mono with 16 bits, and returns when the file is complete. Plays
     * nothing, and does not touch the audio focus.
     *
     * It takes the engine's turn like [speak] and [stream]: it ends the current speech, and a newer text ends it.
     *
     * The file appears only when it is complete, and then replaces the one that was there. If this throws, also after
     * [stop], nothing has changed. Until then, the speech is in a temporary file in the same folder, whose name begins
     * with `.bokbok-` and ends with `.part`. It stays there only if the app is killed.
     *
     * Throws `CancellationException` after [stop], since the file is not there then, and when cancelled;
     * [BokbokException.UnknownVoice] and [BokbokException.SpeedOutOfRange], which do not end the current speech;
     * [BokbokException.Storage] when the file cannot be written, or would be larger than the 4 GB that the format can
     * hold, about 24 hours; [BokbokException.Replaced] when a newer text takes over; [BokbokException.Closed] after
     * [close]; [BokbokException.ModelDamaged] when the model makes no valid sound; [BokbokException.Engine] when the
     * engine fails otherwise, for example for lack of memory. A file that cannot be written has already ended the
     * current speech.
     *
     * @param text What to say. If there is nothing to say, the file has no samples, or silence.
     * @param file The file to write. Its folder has to exist.
     * @param voice One of [voices], in upper or lower case, or null for the first. Or a mix: `"otis+eleanor"` in equal
     * parts, or `"otis:70+eleanor:30"` with a proportion from 0.001 to 1000 for each.
     * @param speed 0.7 to 4. 1 is normal. Below 0.7, the voices would not pronounce clearly.
     * @return How long it is and how fast it was computed.
     */
    public suspend fun save(text: String, file: File, voice: String? = null, speed: Float = 1f): SpeechResult =
        core.save(text, file, voice, Manner(speed))

    /**
     * Ends the current speech, also a paused one, and silences it at once: [speak] returns, an open [stream] ends
     * without an error, and [save] throws `CancellationException`, since there is no file then. A call of `onWord` that
     * is just beginning or running on another thread can still finish.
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
     * [BokbokException.UnknownVoice] and [BokbokException.SpeedOutOfRange], which do not end the current speech;
     * [BokbokException.Replaced] when a newer text takes over; [BokbokException.Closed] after [close];
     * [BokbokException.ModelDamaged] when the model makes no valid sound; [BokbokException.Engine] when the engine
     * fails otherwise, for example for lack of memory.
     *
     * @param text What to say. Text with nothing to say gives no pieces, or silence.
     * @param voice One of [voices], in upper or lower case, or null for the first. Or a mix: `"otis+eleanor"` in equal
     * parts, or `"otis:70+eleanor:30"` with a proportion from 0.001 to 1000 for each.
     * @param speed 0.7 to 4. 1 is normal. Below 0.7, the voices would not pronounce clearly.
     */
    public fun stream(text: String, voice: String? = null, speed: Float = 1f): Flow<SpeechPiece> =
        core.stream(text, voice, Manner(speed))

    /**
     * Ends the current speech and frees the memory. Returns at once: a piece that is being computed finishes in the
     * background. Without this, the memory is never freed.
     */
    override fun close() {
        engine.close()
    }

    public companion object {
        /** Samples per second. The sound is mono. */
        public const val SAMPLE_RATE: Int = 24_000 // `BB_SAMPLE_RATE`, which bokbok_jni.c compares

        /** Whether the engine runs on this device, which has to be 64-bit Arm. If not, [open] throws. */
        public val isSupported: Boolean get() = Native.loaded

        /**
         * The licences of the library and of what it is made from. An app has to show them, for example on a screen of
         * its settings.
         */
        public fun licences(context: Context): String =
            context.resources.openRawResource(R.raw.bokbok_licences).use { it.readBytes().decodeToString() }

        /**
         * Opens a model. Throws [BokbokException.UnsupportedDevice], [BokbokException.ModelMissing],
         * [BokbokException.ModelDamaged], [BokbokException.AcceleratorFailed], or [BokbokException.Engine] if the
         * system lacks something, such as memory. The files are probably good then.
         *
         * Call it directly, from any thread: it does not block. Inside `withContext`, cancelling at the last moment
         * could lose an engine that has just been opened, and its memory with it.
         *
         * @param context Any context of the app.
         * @param files Where the model is.
         * @param threads How many threads compute, 1 to 64. As many as there are fast cores is best, usually two.
         * @param precision The trade between speed and fidelity.
         * @param accelerator What does the heaviest part of the work. Preparing the GPU takes some tenths of a second.
         * @param cpuFallback Whether the CPU does what the GPU cannot, also in the middle of a text: [accelerator] and
         * [acceleratorProblem] then tell. Without it, you get [BokbokException.AcceleratorFailed] and decide what to do.
         * @param managesAudioFocus Whether [speak] requests the audio focus, which lowers the sound of other apps, and
         * gives it back at the end. Turn it off if the app does this itself, for example because it also plays music.
         * Then the app also has to pause when headphones are unplugged, of which Android tells it with
         * `AudioManager.ACTION_AUDIO_BECOMING_NOISY`: the library goes on through the loudspeaker.
         * @param interruptions What calls, other apps and unplugged headphones do to [speak]. Without
         * [managesAudioFocus], these do nothing, and it only counts for a sound output that stops working.
         */
        public suspend fun open(
            context: Context,
            files: BokbokModelFiles,
            threads: Int = 2,
            precision: Precision = Precision.EXACT,
            accelerator: Accelerator = Accelerator.CPU,
            managesAudioFocus: Boolean = true,
            interruptions: InterruptionBehavior = InterruptionBehavior.STOP,
            cpuFallback: Boolean = false,
        ): BokbokTts {
            val app = context.applicationContext // so that no activity is kept
            val engine = Engine.open { loadBokbok(files.files, threads, precision, accelerator, cpuFallback, it) }
            return BokbokTts(engine, interruptions) { Player(app, managesAudioFocus) }
        }
    }
}

/**
 * What [BokbokTts.speak] or [BokbokTts.save] did. Pauses do not count.
 *
 * @property audio The length of the speech. After [BokbokTts.stop], of the part that was ready to be played.
 * @property computing How long it took to compute.
 * @property firstAudio The time from the call until the first sound was ready to be played. For [BokbokTts.save], until
 * the first piece was computed.
 * @property accelerator What did the pieces. [Accelerator.CPU] if it had to take over from the GPU, or if there was
 * nothing to say. Like [BokbokTts.accelerator], it does not tell of a piece that was too long for the GPU.
 */
@ConsistentCopyVisibility
public data class SpeechResult internal constructor(
    val audio: Duration, val computing: Duration, val firstAudio: Duration, val accelerator: Accelerator,
)
