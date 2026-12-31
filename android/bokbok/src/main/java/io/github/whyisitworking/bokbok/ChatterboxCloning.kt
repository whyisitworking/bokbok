package io.github.whyisitworking.bokbok

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Where the file is that makes voices from recordings. Speaking does not need it.
 *
 * @property path The file itself, `chatterbox_nano_clone.ktw`. It must not change while [makeVoice] uses it.
 */
public class ChatterboxCloningFiles(public val path: File) {
    internal val files = ModelFiles(path, listOf(path.name))
}

/**
 * Makes a voice for [ChatterboxTts] from a recording, on the device: [ChatterboxTts.addVoice] then takes the file.
 *
 * **Only clone your own voice, or one whose speaker agreed.** Whoever has the file can speak with that voice: keep it where
 * only the app can read it, and out of backups, as in `Context.noBackupFilesDir`.
 *
 * It works in the background, needs no open [ChatterboxTts], and frees its memory at the end. It cannot be interrupted: if
 * the coroutine is cancelled, this throws `CancellationException` only after the work, and the file can be there then.
 *
 * Throws [BokbokException.Recording] when the recording is of no use, for example too short; [BokbokException.Storage]
 * when the file cannot be written; [BokbokException.ModelMissing] and [BokbokException.ModelDamaged] when something is
 * wrong with the file of [ChatterboxCloningFiles]; [BokbokException.UnsupportedDevice] where [ChatterboxTts.isSupported]
 * is false; [BokbokException.Engine] when it fails otherwise, also for a wrong name.
 *
 * @param samples Mono, -1 to 1. More than 5 seconds of one person, without music or echo; 10 to 15 are best.
 * @param sampleRate Samples per second, 8,000 to 192,000.
 * @param name What to call the voice: up to 64 bytes in UTF-8.
 * @param file The file to write, `.cbv`. Its folder has to exist. It appears only when it is complete, and replaces one
 * that was there.
 */
public suspend fun ChatterboxCloningFiles.makeVoice(
    samples: FloatArray, sampleRate: Int, name: String, file: File,
): Unit = withContext(Dispatchers.IO) {
    checkChatterboxSupport()
    files.check()
    val weights = path.path.toByteArray()
    val status = ChatterboxNative.makeVoice(weights, samples, sampleRate, name.toByteArray(), file.path.toByteArray())
    if (status < 0) throw makingError(lastError(), Native.lastErrorKind(), file)
}

/** What it means when the library cannot make the voice [file]. */
internal fun ChatterboxCloningFiles.makingError(message: String, kind: Int, file: File): BokbokException = when {
    kind == ERROR_RECORDING -> BokbokException.Recording(message)
    kind == ERROR_FILE && message.startsWith("${file.path}: ") ->
        BokbokException.Storage(message.substring(file.path.length - file.name.length))
    else -> files.modelError(message, kind)
}
