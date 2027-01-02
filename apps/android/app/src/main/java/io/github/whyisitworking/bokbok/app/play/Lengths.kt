package io.github.whyisitworking.bokbok.app.play

import io.github.whyisitworking.bokbok.app.voice.SAMPLE_RATE

private const val ENOUGH_TO_MEASURE = 5.0

/**
 * How long each sentence lasts, in seconds: as made where it is made, else from the number of its characters. Before a
 * place that was jumped to, a guess stays as it was, so that a better rate does not change the time up to there.
 *
 * @param firstRate Characters a second until enough is made to measure it.
 */
internal class Lengths(private val sentences: List<IntRange>, private val firstRate: Double) {
    /** The guesses that stay. */
    private val held = arrayOfNulls<Double>(sentences.size)
    private val samples = IntArray(sentences.size)
    private val complete = BooleanArray(sentences.size)
    private var completeSamples = 0L
    private var completeCharacters = 0L
    /** `starts[i]` is where sentence i begins; the last one is the end. */
    private val starts = DoubleArray(sentences.size + 1)
    private var isStale = true

    /** Seconds of the complete sentences. */
    val made: Double get() = completeSamples.toDouble() / SAMPLE_RATE

    /** Characters a second. */
    val rate: Double get() = if (made >= ENOUGH_TO_MEASURE) completeCharacters / made else firstRate

    /** The guesses before this sentence stay as they are now. */
    fun hold(before: Int) {
        val sums = sums()
        for (i in 0 until before) if (!complete[i] && held[i] == null) held[i] = sums[i + 1] - sums[i]
    }

    /** Takes over what another voice or speed took up to this sentence, [times] as long. */
    fun carry(other: Lengths, before: Int, times: Double) {
        for (i in 0 until before) held[i] = other.of(i) * times
        isStale = true
    }

    val total: Double get() = sums()[sentences.size]

    fun set(sentence: Int, size: Int, isComplete: Boolean) {
        if (samples[sentence] == size && complete[sentence] == isComplete) return
        if (complete[sentence]) count(sentence, -1)
        samples[sentence] = size
        complete[sentence] = isComplete
        if (isComplete) count(sentence, 1)
        isStale = true
    }

    fun before(sentence: Int): Double = sums()[sentence]

    fun of(sentence: Int): Double = sums().let { it[sentence + 1] - it[sentence] }

    /** The sentence at this time, and the seconds into it. There has to be at least one sentence. */
    fun at(seconds: Double): Pair<Int, Double> {
        val sums = sums()
        var low = 0
        var high = sentences.lastIndex
        // The last one that begins at or before the time, so that silent sentences are passed over.
        while (low < high) {
            val middle = (low + high + 1) / 2
            if (sums[middle] <= seconds) low = middle else high = middle - 1
        }
        return low to (seconds - sums[low]).coerceIn(0.0, of(low))
    }

    private fun count(sentence: Int, sign: Int) {
        completeSamples += sign * samples[sentence].toLong()
        completeCharacters += sign * sentences[sentence].count().toLong()
    }

    private fun sums(): DoubleArray {
        if (!isStale) return starts
        val rate = rate
        for (i in sentences.indices) {
            val there = samples[i].toDouble() / SAMPLE_RATE
            starts[i + 1] = starts[i] + if (complete[i]) there else maxOf(held[i] ?: (sentences[i].count() / rate), there)
        }
        isStale = false
        return starts
    }
}
