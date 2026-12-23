package io.github.whyisitworking.kittenoxide

/** Why speaking failed. Cancelling a coroutine throws `CancellationException` instead. */
public sealed class KittenException(message: String, cause: Throwable? = null) : Exception(message, cause) {
    /** The device or the app is not 64-bit Arm. See [KittenTts.isSupported]. */
    public class UnsupportedDevice internal constructor() :
        KittenException("The speech engine needs a 64-bit Arm device.")

    /** The model has no file of the name [file] in its folder. */
    public class ModelMissing internal constructor(public val file: String) :
        KittenException("The model file $file is missing.")

    /** A file of the model is damaged or cannot be read. The message says which and why. */
    public class ModelDamaged internal constructor(message: String) :
        KittenException("The model cannot be opened: $message")

    /** The model has no voice of the name [voice]. */
    public class UnknownVoice internal constructor(public val voice: String) :
        KittenException("There is no voice “$voice”.")

    /** The [speed] is not in 0.5 to 4. */
    public class SpeedOutOfRange internal constructor(public val speed: Float) :
        KittenException("The speed $speed is not between 0.5 and 4.")

    /** A newer request took over, or the system stopped the sound. */
    public class Interrupted internal constructor() : KittenException("The speech was interrupted.")

    /** The engine has been closed. */
    public class Closed internal constructor() : KittenException("The speech engine has been closed.")

    /** The sound could not be played. */
    public class AudioOutput internal constructor(message: String, cause: Throwable? = null) :
        KittenException("The sound could not be played: $message", cause)

    /** The model could not be downloaded. Public for the package `kitten-oxide-download`, which throws it. */
    public class Download(message: String, cause: Throwable? = null) :
        KittenException("The model could not be downloaded: $message", cause)

    /** Anything else that the library reports. */
    public class Engine internal constructor(message: String) :
        KittenException("The speech engine failed: $message")
}
