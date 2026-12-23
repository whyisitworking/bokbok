package io.github.whyisitworking.kittenoxide

import android.content.Context
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/** The trade between speed and fidelity. */
public enum class Precision {
    /** Everything in 32-bit floating point. */
    EXACT,

    /** The heaviest part in 16-bit floating point, if the processor supports it. */
    HALF_PRECISION,

    /** The fastest that the processor supports. Changes the sound a little. */
    FAST,
}

/** What does the heaviest part of the work. */
public enum class Accelerator {
    /** Works everywhere. */
    CPU,

    /**
     * The graphics processor, through Vulkan. Faster on some phones, but keeps up to about 170 MB of memory for nano.
     * With [Precision.FAST] it also computes the text model for longer texts. If it fails, the CPU takes over.
     */
    GPU,
}

/**
 * Turns English text into speech, on the device.
 *
 * ```
 * val tts = KittenTts.open(context, KittenModelFiles(File("/some/folder/nano")))
 * tts.stream("Hello there.").collect { samples -> }
 * tts.close()
 * ```
 *
 * It says one text at a time: a new one ends the current one. To speak two at once, open two. All functions can be
 * called from any thread, also from the main one.
 */
public class KittenTts private constructor(internal val engine: Engine) : AutoCloseable {
    /** The names of the voices. The first is the default. */
    public val voices: List<String> get() = engine.voices

    /** What is in use now. Turns into [Accelerator.CPU] if the GPU fails on the way. */
    public val accelerator: Accelerator get() = engine.accelerator

    /** Why the GPU could not be used when opening, or null if it could or was not asked for. */
    public val acceleratorProblem: String? get() = engine.acceleratorProblem

    /**
     * Speaks a text of any length, piece by piece: 24 kHz mono samples in -1 to 1. A piece usually lasts up to 20
     * seconds, and is computed when the collector is done with the one before. Played one right after another, the
     * pieces are the whole speech.
     *
     * The speech begins when the flow is collected, and anew each time. Collecting is also what throws:
     * [KittenException.UnknownVoice] and [KittenException.SpeedOutOfRange], which do not end the current speech;
     * [KittenException.Interrupted] when a newer text takes over; [KittenException.Closed] after [close].
     *
     * @param text What to say. Text with nothing to say gives no pieces, or silence.
     * @param voice One of [voices], in upper or lower case, or null for the first.
     * @param speed 0.5 to 4. 1 is normal.
     */
    public fun stream(text: String, voice: String? = null, speed: Float = 1f): Flow<FloatArray> = flow {
        val request = engine.begin(text, voice, speed)
        try {
            while (true) emit((engine.next(request) ?: break).samples)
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
         * Opens a model. Throws [KittenException.UnsupportedDevice], [KittenException.ModelMissing] or
         * [KittenException.ModelDamaged].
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
         */
        public suspend fun open(
            context: Context,
            files: KittenModelFiles,
            threads: Int = 2,
            precision: Precision = Precision.EXACT,
            accelerator: Accelerator = Accelerator.CPU,
        ): KittenTts = KittenTts(Engine.open(files, threads, precision, accelerator))
    }
}
