package io.github.whyisitworking.bokbok.app.play

import io.github.whyisitworking.bokbok.app.voice.EngineFault
import io.github.whyisitworking.bokbok.app.voice.EngineOptions
import io.github.whyisitworking.bokbok.app.voice.Voice
import io.github.whyisitworking.bokbok.app.voice.Word
import kotlin.time.Duration
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow

enum class Phase {
    /** No text. */ EMPTY,
    /** Not started. */ READY,
    /** The person pressed Play, and the sound is not made yet. */ GETTING_READY,
    PLAYING, PAUSED,
    /** Heard to the end. */ FINISHED;

    /** The person wants to hear it: the button shows Pause. */
    val isRunning get() = this == GETTING_READY || this == PLAYING
}

/** Why it paused, if it was not the person. */
enum class Cause { CALL, OTHER_SOUND, HEADPHONES, FULL, FAILED }

class MadeIn(val speech: Duration, val computing: Duration)

/**
 * @property sentence The one that is heard, or will be next.
 * @property word The word that is heard, in the text. Null before the first and in silence at the start.
 * @property spokenUntil Everything before this place in the text has the strong colour.
 * @property fraction 0 to 1, for the bar.
 * @property madeIn In [Phase.FINISHED], if the whole text was made since it was opened or changed.
 * @property isLocked While a file is being saved. Nothing can be played or changed.
 */
data class PlayerState(
    val phase: Phase = Phase.EMPTY, val sentence: Int = 0, val word: IntRange? = null, val spokenUntil: Int = 0,
    val played: Duration = Duration.ZERO, val total: Duration = Duration.ZERO, val fraction: Float = 0f,
    val cause: Cause? = null, val madeIn: MadeIn? = null, val isLocked: Boolean = false,
)

/** The finished sound of a text, sentence by sentence. */
interface MadeSound {
    val sentences: Int
    /** Samples of this sentence. */
    fun size(sentence: Int): Int
    /** Copies up to `into.size` samples, and returns how many. Zero at the end. */
    fun read(sentence: Int, from: Int, into: ShortArray): Int
    fun words(sentence: Int): List<Word>
}

/** Can be called from any thread. Returns at once; [state] tells what became of it. */
interface SpeechPlayer {
    val state: StateFlow<PlayerState>
    /** Where the sentences of the text are. They cover it without gaps. */
    val sentences: StateFlow<List<IntRange>>
    /** What the page has to tell the person: a model that is missing or damaged. */
    val faults: SharedFlow<EngineFault.Kind>
    /** The graphics chip stopped, and the processor goes on. */
    val gpuStopped: SharedFlow<Unit>

    /** A new text, not playing. Forgets the sound of the one before. */
    fun open(text: String, voice: Voice, speed: Float, sentence: Int = 0)
    /** From the beginning if it was heard to the end. */
    fun play()
    fun pause(cause: Cause? = null)
    fun jumpTo(sentence: Int)
    /** Positive or negative. */
    fun jumpBy(seconds: Int)
    fun jumpToFraction(fraction: Float)
    /** These make the sound again, and go on from the start of the current sentence. */
    fun setVoice(voice: Voice)
    fun setSpeed(speed: Float)
    fun setOptions(options: EngineOptions)
    /** The sound fades out over 5 seconds, then it pauses. */
    fun fadeOut()

    /**
     * Pauses, locks the player, and makes what is missing. The sound can be read until [unlock], which has to be called in any
     * case. Throws [EngineFault], or `IOException` if the phone is full.
     */
    suspend fun makeAll(onProgress: (made: Duration, total: Duration) -> Unit): MadeSound
    fun unlock()
}

/** What the lock screen shows. */
data class NowPlaying(val title: String, val line: String)

sealed interface Sleep {
    data object Off : Sleep
    data class Minutes(val left: Int) : Sleep
    data object EndOfChapter : Sleep
}

interface SleepTimer {
    val state: StateFlow<Sleep>
    fun set(sleep: Sleep)
    /** The page asks before it goes on with the next chapter. True if it has to stop here; the timer is then off. */
    fun stopsAtChapterEnd(): Boolean
}
