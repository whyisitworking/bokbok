package io.github.whyisitworking.bokbok

import java.io.File
import java.util.concurrent.ExecutorService

/**
 * The functions in `chatterbox_jni.c`: the C API of `bokbok_chatterbox.h`, as [Native] is that of `bokbok.h`. They exist
 * if [Native.loaded] says so, which has to be asked first.
 */
internal object ChatterboxNative {
    external fun isSupported(): Boolean
    external fun open(model: ByteArray): Long
    external fun free(tts: Long)
    external fun voiceName(tts: Long, i: Int): ByteArray?
    external fun setMethod(tts: Long, method: Int): Int
    external fun setWatermark(tts: Long, on: Boolean): Int
    external fun setCacheFolder(tts: Long, folder: ByteArray): Int
    external fun setAccelerator(tts: Long, accelerator: Int): Int
    external fun setCpuFallback(tts: Long, allowed: Boolean): Int
    external fun getAccelerator(tts: Long): Int
    external fun acceleratorProblem(tts: Long): ByteArray?
    external fun prepareDefaultVoice(tts: Long): Int
    external fun addVoice(tts: Long, file: ByteArray): Int
    external fun removeVoice(tts: Long, name: ByteArray): Int

    /** With the settings, which count from this text on. */
    external fun start(
        tts: Long, text: ByteArray, voice: ByteArray?,
        temperature: Float, topP: Float, topK: Int, repetitionPenalty: Float, seed: Long,
    ): Int
    external fun next(tts: Long, piece: Array<FloatArray?>): Int
    external fun wordTexts(tts: Long): ByteArray
    external fun wordPlaces(tts: Long): LongArray
    external fun makeVoice(
        weights: ByteArray, samples: FloatArray, sampleRate: Int, name: ByteArray, file: ByteArray,
    ): Int
}

private class ChatterboxNativeModel(private val tts: Long, files: ModelFiles) : NativeModel(files) {
    override val accelerator get() = acceleratorOf(ChatterboxNative.getAccelerator(tts))
    override val acceleratorProblem get() = ChatterboxNative.acceleratorProblem(tts)?.decodeToString()

    override fun addVoice(file: File): List<String> {
        // Not `ModelDamaged`: it is not the model that has to be downloaded again.
        if (ChatterboxNative.addVoice(tts, file.path.toByteArray()) < 0) {
            throw BokbokException.Engine(lastError().replace(file.path, file.name))
        }
        return chatterboxVoices(tts)
    }

    override fun removeVoice(name: String): List<String> {
        if (ChatterboxNative.removeVoice(tts, name.toByteArray()) < 0) {
            // What was computed of the voice, and cannot be deleted.
            if (Native.lastErrorKind() == ERROR_FILE) throw BokbokException.Storage(lastError())
            throw BokbokException.Engine(lastError())
        }
        return chatterboxVoices(tts)
    }

    // There is only one speed.
    override fun nativeStart(text: ByteArray, voice: ByteArray?, manner: Manner) = with(manner.sampling) {
        ChatterboxNative.start(tts, text, voice, temperature, topP, topK, repetitionPenalty, manner.seed)
    }
    override fun nativeNext(piece: Array<FloatArray?>) = ChatterboxNative.next(tts, piece)
    override fun nativeWordTexts() = ChatterboxNative.wordTexts(tts)
    override fun nativeWordPlaces() = ChatterboxNative.wordPlaces(tts)
    override fun free() = ChatterboxNative.free(tts)
}

private fun chatterboxVoices(tts: Long) = voiceNames { ChatterboxNative.voiceName(tts, it) }

/** Throws if the engine does not run on this device. */
internal fun checkChatterboxSupport() {
    if (!Native.loaded) throw BokbokException.UnsupportedDevice()
    if (!ChatterboxNative.isSupported()) {
        throw BokbokException.UnsupportedDevice("Chatterbox Nano needs a processor with ARMv8.2.")
    }
}

/** For [Engine.open]. Keeps what it computes of the voice in [prepared], a folder that has nothing else. */
internal fun loadChatterbox(
    files: ModelFiles, method: ChatterboxMethod?, accelerator: Accelerator, cpuFallback: Boolean, watermark: Boolean,
    prepared: File, thread: ExecutorService,
): Engine {
    checkChatterboxSupport()
    files.check()
    val tts = ChatterboxNative.open(files.path.path.toByteArray())
    if (tts == 0L) throw files.modelError(lastError(), Native.lastErrorKind())
    try {
        fun check(status: Int) {
            if (status < 0) throw files.modelError(lastError(), Native.lastErrorKind())
        }
        val folder = preparedFolder(prepared, files.path.resolveSibling(files.names[0]))
        check(ChatterboxNative.setCacheFolder(tts, folder.path.toByteArray()))
        check(ChatterboxNative.setMethod(tts, method.native))
        check(ChatterboxNative.setWatermark(tts, watermark))
        check(ChatterboxNative.setCpuFallback(tts, cpuFallback))
        check(ChatterboxNative.setAccelerator(tts, accelerator.native))
        check(ChatterboxNative.prepareDefaultVoice(tts)) // so that the first speech does not wait for it
        return Engine(ChatterboxNativeModel(tts, files), chatterboxVoices(tts), thread, ::checkedPlainVoice)
    } catch (e: Throwable) {
        ChatterboxNative.free(tts)
        throw e
    }
}

/** The folder in [root] for this file of a model. Deletes those of others, which nobody would use any more. */
internal fun preparedFolder(root: File, model: File): File {
    val folder = File(root, "${model.length()}-${model.lastModified()}")
    root.listFiles { file -> file != folder }?.forEach { it.deleteRecursively() }
    return folder
}

/**
 * As [checkedVoice], for a model that cannot mix voices. The exact name first: the library tells É from é, and an app can
 * add both.
 */
internal fun checkedPlainVoice(voice: String, voices: List<String>): String =
    voices.find { it == voice } ?: voices.find { it.equals(voice, ignoreCase = true) }
        ?: throw BokbokException.UnknownVoice(voice, hasMixes = false)

/** `BB_CHATTERBOX_…`, which chatterbox_jni.c compares when it is compiled: change both. */
private val ChatterboxMethod?.native
    get() = when (this) {
        ChatterboxMethod.FAST -> 0
        ChatterboxMethod.BALANCED -> 1
        ChatterboxMethod.ORIGINAL -> 2
        null -> 3 // the voice decides
    }
