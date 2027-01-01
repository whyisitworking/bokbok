package io.github.whyisitworking.bokbok.app.voice

import android.net.Uri
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow

enum class Method { FAST, BALANCED, ORIGINAL }

/** What the person chose under Advanced. [method] and [watermark] are for Chatterbox only, [fast] for the others. */
data class EngineOptions(
    val gpu: Boolean = true, val fast: Boolean = true,
    val method: Method = Method.BALANCED, val watermark: Boolean = true,
)

/**
 * A word and where it is. In a [Piece]: [source] in the text that was given, [start] and [end] in samples from the
 * beginning of the stream. In a [MadeSound]: [source] in the whole text, [start] and [end] from the beginning of its sentence.
 */
class Word(val source: IntRange, val start: Long, val end: Long)

/** Speech, 24 kHz, one channel, -1 to 1. */
class Piece(val samples: FloatArray, val words: List<Word>)

const val SAMPLE_RATE = 24_000

class EngineFault(val kind: Kind, cause: Throwable? = null) : Exception(kind.name, cause) {
    enum class Kind {
        /** Its files are not there. */ MISSING,
        /** Its files are broken. */ DAMAGED,
        /** Something else speaks with the engine now, or it was closed. Not an error for the person. */ REPLACED,
        /** This phone cannot run it. */ UNSUPPORTED,
        /** Anything else, such as too little memory. */ OTHER,
    }
}

interface SpeechEngine {
    /** Whether the graphics chip is at work. Can turn false in the middle of a text. */
    val usesGpu: Boolean
    /** Whether the graphics chip was asked for, but could not even be started. */
    val gpuRefused: Boolean

    /**
     * Speaks the text piece by piece. The next piece is computed when the collector is done with the one before.
     * A newer call ends this one, which then throws [EngineFault.Kind.REPLACED]. Throws only [EngineFault].
     */
    fun stream(text: String, voice: Voice, speed: Float): Flow<Piece>
}

/** One engine is open at a time. */
interface Engines {
    /** The engine for this voice, opened if needed. Closes another one first. Throws [EngineFault]. */
    suspend fun get(voice: Voice, options: EngineOptions): SpeechEngine
    /** Before the files of a model are deleted, and before a voice is made. */
    suspend fun close()
}

/** Short sounds besides the player: samples of voices, a recording, a saved file. A new one ends the one before. */
interface Previews {
    /** The key of what is heard now: a [Voice.key], or what was given as `key`. */
    val playing: StateFlow<String?>
    /** The sample inside the app for a voice that comes with a model. For mixes and own voices, the engine speaks. */
    fun hear(voice: Voice, options: EngineOptions)
    fun hear(key: String, samples: FloatArray, sampleRate: Int)
    fun hear(key: String, audio: Uri)
    fun stop()
}
