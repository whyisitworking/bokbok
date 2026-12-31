package io.github.whyisitworking.bokbok

import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds

/**
 * A piece of speech, from [BokbokTts.stream].
 *
 * @property samples 24 kHz mono, in -1 to 1.
 * @property words The words that are heard in it, in order. What makes no sound, like a dash, is not among them. A word
 * too long for one piece is in each that has a part of it.
 */
public class SpeechPiece internal constructor(public val samples: FloatArray, public val words: List<SpokenWord>)

/**
 * A word and when it is heard, for captions and highlighting.
 *
 * The times come from the lengths that the model plans for its sounds. After pauses, sounds began within about 0.05 s
 * of them in most measurements.
 *
 * @property text The word as it is spoken, with its punctuation: "$5" makes the words "five" and "dollars".
 * Kokoro reports it as one word, "$5".
 * @property source Where it is in the text that was given, so that `text.substring(source)` is what was written. That
 * may include silent characters next to it, such as a dash or an emoji. Words that were written as one, like those of
 * "$5", all have the same, and so do all words of a longer stretch that is spelled out, like "3 + 4 = 7".
 */
public class SpokenWord internal constructor(
    public val text: String, public val source: IntRange, internal val firstSample: Long, private val endSample: Long,
) {
    /** When it begins, counted from the start of the whole speech. */
    public val start: Duration get() = duration(firstSample)

    /** When it ends, counted from the start of the whole speech. */
    public val end: Duration get() = duration(endSample)

    override fun toString(): String = "$text ($start to $end)"
}

/** How long this many samples last. */
internal fun duration(samples: Long): Duration = (samples.toDouble() / BokbokTts.SAMPLE_RATE).seconds
