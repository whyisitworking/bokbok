package io.github.whyisitworking.kittenoxide

/**
 * Why something failed. Cancelling a coroutine throws `CancellationException` instead, and so does [KittenTts.stop] for
 * [KittenTts.save].
 *
 * Minor versions may add classes, so a `when` needs an `else`.
 */
public abstract class KittenException internal constructor(message: String, cause: Throwable? = null) :
    Exception(message, cause) {
    /** The device or the app is not 64-bit Arm. See [KittenTts.isSupported]. */
    public class UnsupportedDevice internal constructor() :
        KittenException("The speech engine needs a 64-bit Arm device.")

    /**
     * The model has no file of the name [file] in its folder. If the model was downloaded, download it again: another
     * call of `deleteDownload` may have found just then that a file which models share is damaged.
     */
    public class ModelMissing internal constructor(public val file: String) :
        KittenException("The model file $file is missing.")

    /**
     * A file of the model is damaged. The message says which and why. Some damage shows only when the model speaks. If
     * the model was downloaded, delete it with `deleteDownload`, and download it again.
     */
    public class ModelDamaged internal constructor(message: String) :
        KittenException("The model is damaged: $message")

    /** The model has no voice of the name [voice], or this is not how to write a mix of voices. */
    public class UnknownVoice internal constructor(public val voice: String) :
        KittenException(
            if (voice.none { it in ":+" }) "There is no voice “$voice”."
            else "“$voice” should look like “a+b”, or like “a:70+b:30” with numbers from 0.001 to 1000.",
        )

    /** The [speed] is not in 0.7 to 4. */
    public class SpeedOutOfRange internal constructor(public val speed: Float) :
        KittenException("The speed $speed is not between 0.7 and 4.")

    /**
     * The system stopped the sound, for example for a call, or because the headphones were unplugged. Not with
     * [InterruptionBehavior.PAUSE].
     */
    public class Interrupted internal constructor() : KittenException("The speech was interrupted.")

    /** A newer call of [KittenTts.speak], [KittenTts.save] or [KittenTts.stream] took over. */
    public class Replaced internal constructor() : KittenException("A newer text took over.")

    /** The engine has been closed. */
    public class Closed internal constructor() : KittenException("The speech engine has been closed.")

    /** The sound could not be played. */
    public class AudioOutput internal constructor(message: String, cause: Throwable? = null) :
        KittenException("The sound could not be played: $message", cause)

    /** The model could not be downloaded. Public for the package `kitten-oxide-download`, which throws it. */
    public class Download(message: String, cause: Throwable? = null) :
        KittenException("The model could not be downloaded: $message", cause)

    /**
     * A file of the model, or the one of [KittenTts.save], could not be written or deleted, for example because there
     * is not enough free space. Public for the package `kitten-oxide-download`, which throws it.
     */
    public class Storage(message: String, cause: Throwable? = null) :
        KittenException("A file could not be written or deleted: $message", cause)

    /** Anything else that the library reports, also when the system lacks something to open a model. */
    public class Engine internal constructor(message: String) :
        KittenException("The speech engine failed: $message")
}
