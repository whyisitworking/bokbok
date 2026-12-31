package io.github.whyisitworking.bokbok

import android.os.Build

/**
 * The functions in `bokbok_jni.c`: the C API of `bokbok.h`, with text as UTF-8. Use a handle from one thread at a
 * time. [lastError] and [lastErrorKind] belong to the thread of the call that failed.
 */
internal object Native {
    /** Whether the functions below exist on this device. */
    val loaded: Boolean = "arm64-v8a" in Build.SUPPORTED_ABIS && try {
        System.loadLibrary("bokbok_jni")
        true
    } catch (_: LinkageError) { // for example in a 32-bit app
        false
    }

    /** What went wrong. Only for use after a call that failed, or a [setAccelerator] that did not do as it was told. */
    external fun lastError(): ByteArray

    /** A `BB_ERROR_*`, see [ERROR_DAMAGED_FILE]. */
    external fun lastErrorKind(): Int

    /** 0 if it failed. */
    external fun open(model: ByteArray, threads: Int): Long
    external fun free(tts: Long)

    /** Null if [i] is out of range. */
    external fun voiceName(tts: Long, i: Int): ByteArray?
    external fun setPrecision(tts: Long, mode: Int): Int
    external fun setAccelerator(tts: Long, accelerator: Int): Int
    external fun setCpuFallback(tts: Long, allowed: Boolean): Int
    external fun getAccelerator(tts: Long): Int
    external fun start(tts: Long, text: ByteArray, voice: ByteArray?, speed: Float): Int

    /** 1 if there is a next piece, which is then in [piece] as its only element. 0 at the end, and -1 if it failed. */
    external fun next(tts: Long, piece: Array<FloatArray?>): Int

    /** The words in the piece that [next] returned last: their texts, each with a zero after it. */
    external fun wordTexts(tts: Long): ByteArray

    /** Four numbers for each of them: from and until which byte of the text, and which sample of the whole speech. */
    external fun wordPlaces(tts: Long): LongArray
}
