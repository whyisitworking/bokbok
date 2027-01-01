package io.github.whyisitworking.bokbok.app.play

import io.github.whyisitworking.bokbok.app.voice.Piece
import io.github.whyisitworking.bokbok.app.voice.Word
import kotlin.math.abs

/** Cuts what an engine makes of the text from sentence [first] to the end into sentences. */
class PieceCutter(private val text: String, private val sentences: List<IntRange>, first: Int) {
    private val offset = sentences[first].first
    private var taken = 0L
    private var current = first
    private var isDone = false
    private var began = 0L

    fun cut(piece: Piece): List<Part> {
        val parts = mutableListOf<Part>()
        val words = mutableListOf<Word>()
        var from = 0
        var previous: Word? = null
        for (word in piece.words) {
            val source = word.source.first + offset..word.source.last + offset
            val sentence = sentences.indexOfLast { it.first <= source.first }.coerceAtLeast(current)
            if (sentence != current) {
                val at = previous?.let { quietest(piece.samples, middle(it, piece), middle(word, piece)) } ?: 0
                if (!isDone || at > from || words.isNotEmpty()) parts += part(piece, from, at, words, true)
                for (silent in current + 1 until sentence) parts += silent(silent)
                words.clear()
                from = at
                began = taken + at
                current = sentence
                isDone = false
            }
            words += Word(source, (word.start - began).coerceAtLeast(0), (word.end - began).coerceAtLeast(0))
            previous = word
        }
        val last = previous
        if (last != null) {
            val rest = last.source.last + offset + 1..sentences[current].last
            isDone = rest.none { Character.isLetterOrDigit(text[it]) }
            parts += part(piece, from, piece.samples.size, words, isDone)
        } else if (!isDone) {
            parts += part(piece, from, piece.samples.size, words, false)
        }
        taken += piece.samples.size
        return parts
    }

    /** The stream has ended: what is still open is complete, and what never came is silent. */
    fun end(): List<Part> {
        val open = if (isDone) current + 1 else current
        current = sentences.lastIndex
        isDone = true
        return (open..sentences.lastIndex).map(::silent)
    }

    private fun silent(sentence: Int) = Part(sentence, ShortArray(0), emptyList(), true)

    private fun part(piece: Piece, from: Int, to: Int, words: List<Word>, isComplete: Boolean) =
        Part(current, toPcm(piece.samples.copyOfRange(from, to)), words.toList(), isComplete)

    private fun middle(word: Word, piece: Piece) =
        ((word.start + word.end) / 2 - taken).toInt().coerceIn(0, piece.samples.size)

    /** The middle of the quietest 10 ms between two places. */
    private fun quietest(samples: FloatArray, from: Int, to: Int): Int {
        var best = (from + to) / 2
        var smallest = Float.MAX_VALUE
        for (start in from..to - WINDOW step WINDOW / 2) {
            var sum = 0f
            for (i in start until start + WINDOW) sum += abs(samples[i])
            if (sum < smallest) {
                smallest = sum
                best = start + WINDOW / 2
            }
        }
        return best
    }

    private companion object {
        const val WINDOW = 240
    }
}
