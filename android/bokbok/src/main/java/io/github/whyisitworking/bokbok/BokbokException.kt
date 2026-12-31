package io.github.whyisitworking.bokbok

/**
 * Why something failed. Cancelling a coroutine throws `CancellationException` instead, and so does [BokbokTts.stop] for
 * [BokbokTts.save].
 *
 * Minor versions may add classes, so a `when` needs an `else`.
 */
public abstract class BokbokException internal constructor(message: String, cause: Throwable? = null) :
    Exception(message, cause) {
    /**
     * The device or the app is not 64-bit Arm, or, for [ChatterboxTts], the processor is too old. See
     * [BokbokTts.isSupported] and [ChatterboxTts.isSupported].
     */
    public class UnsupportedDevice internal constructor(
        needs: String = "The speech engine needs a 64-bit Arm device.",
    ) : BokbokException(needs)

    /**
     * The model has no file of the name [file] in its folder. If the model was downloaded, download it again: another
     * call of `deleteDownload` may have found just then that a file which models share is damaged.
     */
    public class ModelMissing internal constructor(public val file: String) :
        BokbokException("The model file $file is missing.")

    /**
     * A file of the model is damaged. The message says which and why. Some damage shows only when the model speaks. If
     * the model was downloaded, delete it with `deleteDownload`, and download it again.
     */
    public class ModelDamaged internal constructor(message: String) :
        BokbokException("The model is damaged: $message")

    /**
     * The [Accelerator] that was asked for cannot do the work on this device, or has failed in the middle of a text, and
     * `cpuFallback` is off. To go on, close the engine and open it again, for example with [Accelerator.CPU]. A
     * [ChatterboxTts] can still speak other texts if only the memory was short, or a sentence too long for the GPU: more
     * than 28 s, the voice's own recording of up to 10 s included. The message says so.
     */
    public class AcceleratorFailed internal constructor(message: String) :
        BokbokException("The GPU cannot do the work: $message")

    /** The model has no voice of the name [voice], or this is not how to write a mix of voices. */
    public class UnknownVoice internal constructor(public val voice: String, hasMixes: Boolean = true) :
        BokbokException(
            if (!hasMixes || voice.none { it in ":+" }) "There is no voice “$voice”."
            else "“$voice” should look like “a+b”, or like “a:70+b:30” with numbers from 0.001 to 1000.",
        )

    /** No voice can be made from the recording. The message says why, for example that it is too short. */
    public class Recording internal constructor(message: String) :
        BokbokException("No voice can be made from this recording: $message")

    /** The [speed] is not in 0.7 to 4. */
    public class SpeedOutOfRange internal constructor(public val speed: Float) :
        BokbokException("The speed $speed is not between 0.7 and 4.")

    /**
     * The system stopped the sound, for example for a call, or because the headphones were unplugged. Not with
     * [InterruptionBehavior.PAUSE].
     */
    public class Interrupted internal constructor() : BokbokException("The speech was interrupted.")

    /** A newer call of [BokbokTts.speak], [BokbokTts.save] or [BokbokTts.stream] took over. */
    public class Replaced internal constructor() : BokbokException("A newer text took over.")

    /** The engine has been closed. */
    public class Closed internal constructor() : BokbokException("The speech engine has been closed.")

    /** The sound could not be played. */
    public class AudioOutput internal constructor(message: String, cause: Throwable? = null) :
        BokbokException("The sound could not be played: $message", cause)

    /** The model could not be downloaded. Public for the package `bokbok-download`, which throws it. */
    public class Download(message: String, cause: Throwable? = null) :
        BokbokException("The model could not be downloaded: $message", cause)

    /**
     * A file of the model or of a voice, or the one of [BokbokTts.save], could not be written or deleted, for example
     * because there is not enough free space. Public for the package `bokbok-download`, which throws it.
     */
    public class Storage(message: String, cause: Throwable? = null) :
        BokbokException("A file could not be written or deleted: $message", cause)

    /** Anything else that the library reports, also when the system lacks something to open a model. */
    public class Engine internal constructor(message: String) :
        BokbokException("The speech engine failed: $message")
}
