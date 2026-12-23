package com.example.kittendemo

import android.os.Process
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExecutorCoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.Executors
import kotlin.time.Duration
import kotlin.time.Duration.Companion.nanoseconds
import kotlin.time.DurationUnit
import kotlin.time.toDuration

/** What computes the vocoder's convolutions, the heaviest part of the work. */
enum class Backend { CPU, VULKAN }

/** A stretch of speech, and what went into it. */
class Piece(val samples: FloatArray, val words: List<Word>, val computing: Duration, val backend: Backend)

/**
 * A word as it is spoken, for captions and highlighting. [range] is where it is written in the text: "$5" is one range for
 * the words "five" and "dollars". [start] and [end] are when it is heard, counted from the start of the whole text.
 */
class Word(val text: String, val range: IntRange, val start: Duration, val end: Duration)

/** The text-to-speech library with one model loaded. Everything native runs on a thread of its own, one call at a time. */
class KittenTts private constructor(private val handle: Long, private val thread: ExecutorCoroutineDispatcher) {
    val voices: List<String> = Native.voices(handle).toList()

    /** Returns why Vulkan cannot be used, or null if all is well. The first switch to Vulkan takes some tenths of a second. */
    suspend fun use(backend: Backend): String? =
        withContext(thread) { Native.setGpu(handle, backend == Backend.VULKAN)?.removePrefix("kitten: ") }

    /** The faster mode changes the sound a little. */
    suspend fun setFast(fast: Boolean) = withContext(thread) { Native.setFast(handle, fast) }

    /** Speaks a text piece by piece, at most two pieces ahead of the collector. Collect one text at a time. */
    fun speak(text: String, voice: String, speed: Float): Flow<Piece> = flow {
        // This starts even if it has been cancelled already, and then the library may be closed.
        currentCoroutineContext().ensureActive()
        var began = System.nanoTime()
        val indices = indicesOfBytes(text)
        Native.start(handle, text.replace('\u0000', ' ').toByteArray(), voice.toByteArray(), speed)
        while (true) {
            val samples = Native.next(handle) ?: break
            val computing = (System.nanoTime() - began).nanoseconds
            // Read after each piece: a GPU that fails on the way is replaced by the CPU.
            val backend = if (Native.usesGpu(handle)) Backend.VULKAN else Backend.CPU
            emit(Piece(samples, words(indices), computing, backend)) // waits while the collector is behind, so not timed
            began = System.nanoTime()
        }
    }.buffer(1).flowOn(thread)

    /** The words of the piece made last. */
    private fun words(indices: IntArray): List<Word> {
        val numbers = Native.wordNumbers(handle)
        return Native.wordTexts(handle).mapIndexed { i, text ->
            val (textStart, textEnd, start, end) = numbers.slice(4 * i until 4 * i + 4)
            fun time(sample: Long) = (sample.toDouble() / SAMPLE_RATE).toDuration(DurationUnit.SECONDS)
            Word(String(text), indices[textStart.toInt()] until indices[textEnd.toInt()], time(start), time(end))
        }
    }

    /** Frees the library once the running call has ended. Nothing else may be called afterwards. */
    fun close() {
        CoroutineScope(thread).launch { Native.close(handle) }
        thread.close() // still runs what was queued
    }

    companion object {
        const val SAMPLE_RATE = 24_000

        /** Loads for example `models/nano`: `nano.ktw`, `nano_en.ktv` and `en_frontend.ktf`. */
        suspend fun open(model: File, threads: Int = 2): KittenTts {
            val thread = Executors.newSingleThreadExecutor { work ->
                Thread({
                    Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY) // someone is waiting to hear it
                    work.run()
                }, "kitten")
            }.asCoroutineDispatcher()
            var opened: KittenTts? = null
            try {
                return withContext(thread) {
                    KittenTts(Native.open(model.path.toByteArray(), threads), thread).also { opened = it }
                }
            } catch (e: Throwable) {
                opened?.close() ?: thread.close() // when cancelled, it may have opened all the same
                throw e
            }
        }
    }
}

/** For every byte of the text in UTF-8, and its end, the index of the character it belongs to. */
private fun indicesOfBytes(text: String): IntArray {
    val indices = IntArray(3 * text.length + 1) // no character of a String takes more
    var bytes = 0
    var i = 0
    while (i < text.length) {
        val isPair = text[i].isHighSurrogate() && i + 1 < text.length && text[i + 1].isLowSurrogate()
        val size = when {
            isPair -> 4
            text[i].isSurrogate() -> 1 // half a pair is written as "?"
            text[i].code < 0x80 -> 1
            text[i].code < 0x800 -> 2
            else -> 3
        }
        repeat(size) { indices[bytes++] = i }
        i += if (isPair) 2 else 1
    }
    indices[bytes] = text.length
    return indices.copyOf(bytes + 1)
}

/** The functions in `kitten_jni.c`. They throw [IllegalStateException] with the library's message. */
private object Native {
    init {
        System.loadLibrary("kitten_jni")
    }

    external fun open(model: ByteArray, threads: Int): Long
    external fun close(tts: Long)
    external fun voices(tts: Long): Array<String>
    external fun setFast(tts: Long, fast: Boolean)
    external fun setGpu(tts: Long, gpu: Boolean): String?
    external fun usesGpu(tts: Long): Boolean
    external fun start(tts: Long, text: ByteArray, voice: ByteArray, speed: Float)
    external fun next(tts: Long): FloatArray?
    external fun wordTexts(tts: Long): Array<ByteArray>

    /** Four for each word: where it is written, in bytes, and when it is heard, in samples; start and end of each. */
    external fun wordNumbers(tts: Long): LongArray
}
