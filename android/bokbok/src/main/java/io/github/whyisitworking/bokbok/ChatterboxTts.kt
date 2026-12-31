package io.github.whyisitworking.bokbok

import android.content.Context
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow
import java.io.File

/** How [ChatterboxTts] shapes the sound. Minor versions may add some, so a `when` needs an `else`. */
public enum class ChatterboxMethod {
    /** In one step. The fastest, but some sounds come out rough. */
    FAST,

    /** In two steps, with what it has computed of the voice once. */
    BALANCED,

    /** In two steps, and computes the voice anew for every piece, as the original program does. The slowest. */
    ORIGINAL,
}

/**
 * Turns English text into speech with Chatterbox Nano, on the device. It speaks with more expression than the models of
 * [BokbokTts], but needs more computing and more memory: use the GPU, which is the default here.
 *
 * ```
 * val tts = ChatterboxTts.open(context, ChatterboxModelFiles(File("/some/folder/chatterbox_nano")))
 * tts.speak("Hello there.")
 * tts.close()
 * ```
 *
 * Its functions do what those of [BokbokTts] with the same names do, and throw the same. There are no mixes of voices,
 * and there is only one speed. Text that consists of white space only is silent.
 *
 * It says one text at a time: a new one ends the current one. All functions can be called from any thread, also from the
 * main one.
 */
public class ChatterboxTts internal constructor(
    private val engine: Engine, interruptions: InterruptionBehavior = InterruptionBehavior.STOP,
    makeOutput: () -> AudioOutput,
) : AutoCloseable {
    private val core = Core(engine, interruptions, makeOutput)

    /** The names of the voices. The first is the default. */
    public val voices: List<String> get() = engine.voices

    /** What is in use now. With `cpuFallback`, it turns into [Accelerator.CPU] if the GPU fails on the way. */
    public val accelerator: Accelerator get() = engine.accelerator

    /**
     * With `cpuFallback`: why the GPU is not in use although it was asked for, or null if there is no such problem. It can
     * also fail later, while it speaks: the CPU then goes on with the text.
     */
    public val acceleratorProblem: String? get() = engine.acceleratorProblem

    /** What [speak] is doing, for example for a button that pauses and resumes. */
    public val state: StateFlow<SpeechState> get() = core.state

    /**
     * Speaks a text of any length aloud, and returns when the last of it has been heard, or after [stop]. As
     * [BokbokTts.speak].
     *
     * @param text What to say. If there is nothing to say, this returns without an error.
     * @param voice One of [voices], in upper or lower case, or null for the first.
     * @param onWord Is called when a word begins to be heard. The times are estimates: in our test, the word shown was the
     * one heard 88.5% of the time.
     * @return How long it was and how fast it was computed.
     */
    public suspend fun speak(
        text: String, voice: String? = null, onWord: ((SpokenWord) -> Unit)? = null,
    ): SpeechResult = core.speak(text, voice, speed = 1f, onWord)

    /** Silences [speak] at once, which then waits. As [BokbokTts.pause]. */
    public fun pause() {
        core.pause()
    }

    /**
     * Goes on where the voice stopped. As [BokbokTts.resume].
     *
     * @return Whether it speaks again.
     */
    public suspend fun resume(): Boolean = core.resume()

    /**
     * Writes a text of any length to a WAV file, 24 kHz mono with 16 bits, and returns when the file is complete. As
     * [BokbokTts.save].
     *
     * @param file The file to write. Its folder has to exist.
     * @param voice One of [voices], in upper or lower case, or null for the first.
     */
    public suspend fun save(text: String, file: File, voice: String? = null): SpeechResult =
        core.save(text, file, voice, speed = 1f)

    /** Ends the current speech, also a paused one, and silences it at once. As [BokbokTts.stop]. */
    public fun stop() {
        engine.endCurrent()
    }

    /**
     * Speaks a text of any length, piece by piece: samples in -1 to 1 at [BokbokTts.SAMPLE_RATE], and the words in them.
     * As [BokbokTts.stream].
     *
     * @param voice One of [voices], in upper or lower case, or null for the first.
     */
    public fun stream(text: String, voice: String? = null): Flow<SpeechPiece> = core.stream(text, voice, speed = 1f)

    /**
     * Ends the current speech and frees the memory. Returns at once: a piece that is being computed finishes in the
     * background. Without this, the memory is never freed.
     */
    override fun close() {
        engine.close()
    }

    public companion object {
        /**
         * Whether the engine runs on this device: 64-bit Arm, with a processor that has ARMv8.2 with half precision and dot
         * products. If not, [open] throws.
         */
        public val isSupported: Boolean get() = Native.loaded && ChatterboxNative.isSupported()

        /**
         * Opens a model, and prepares its first voice, so that the first speech does not wait for it. What it computes for
         * that stays in the app's files for the next time. Call it as [BokbokTts.open], which throws the same.
         *
         * @param context Any context of the app.
         * @param files Where the model is.
         * @param accelerator What shapes the sound. On phones, the CPU is several times slower than the GPU and may be too
         * slow to speak without gaps.
         * @param method The trade between speed and sound.
         * @param cpuFallback Whether the CPU does what the GPU cannot, also in the middle of a text: [accelerator] and
         * [acceleratorProblem] then tell. Without it, you get [BokbokException.AcceleratorFailed] and decide what to do.
         * @param watermark Whether the speech has Perth, a mark by Resemble AI that is hard to hear, and by which software
         * can tell that no person spoke.
         * @param interruptions What calls, other apps and unplugged headphones do to [speak].
         * @param managesAudioFocus Whether [speak] requests the audio focus. See [BokbokTts.open].
         */
        public suspend fun open(
            context: Context,
            files: ChatterboxModelFiles,
            accelerator: Accelerator,
            method: ChatterboxMethod = ChatterboxMethod.BALANCED,
            watermark: Boolean = true,
            interruptions: InterruptionBehavior = InterruptionBehavior.STOP,
            managesAudioFocus: Boolean = true,
            cpuFallback: Boolean = false,
        ): ChatterboxTts {
            val app = context.applicationContext // so that no activity is kept
            // Not in the folder of the downloads, which deletes what it does not know.
            val prepared = File(app.noBackupFilesDir, "bokbok-chatterbox-voices")
            val engine = Engine.open {
                loadChatterbox(files.files, method, accelerator, cpuFallback, watermark, prepared, it)
            }
            return ChatterboxTts(engine, interruptions) { Player(app, managesAudioFocus) }
        }
    }
}
