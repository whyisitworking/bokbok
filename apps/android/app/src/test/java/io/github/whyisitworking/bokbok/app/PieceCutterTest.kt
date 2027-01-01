package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.play.Part
import io.github.whyisitworking.bokbok.app.play.PieceCutter
import io.github.whyisitworking.bokbok.app.voice.Piece
import io.github.whyisitworking.bokbok.app.voice.Word
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PieceCutterTest {
    // One character is 240 samples. Letters are loud, spaces silent.
    private fun piece(text: String, from: Int, to: Int, base: Int = 0): Piece {
        val part = text.substring(from, to)
        return Piece(
            FloatArray(part.length * 240) { if (part[it / 240].isWhitespace()) 0f else 0.5f },
            Regex("\\S+").findAll(part).map { word ->
                val start = from - base + word.range.first
                Word(start..start + word.value.length - 1, start * 240L, (start + word.value.length) * 240L)
            }.toList(),
        )
    }
    private val text = "One two. Three. Four five six."
    private val sentences = listOf(0..8, 9..15, 16..29)

    @Test fun `cuts a piece in the silence between sentences`() {
        val parts = PieceCutter(text, sentences, 0).cut(piece(text, 0, 30))
        assertEquals(listOf(0, 1, 2), parts.map { it.sentence })
        assertTrue(parts.all { it.isComplete })
        assertEquals(30 * 240, parts.sumOf { it.samples.size }) // nothing lost
        assertEquals(8.5 * 240, parts[0].samples.size.toDouble(), 120.0) // in the space after "two."
        assertEquals(listOf(9..14), parts[1].words.map { it.source })
        assertTrue(parts[1].words.single().start in 0..240)
    }

    @Test fun `a sentence can come in two pieces`() {
        val cutter = PieceCutter(text, sentences, 0)
        val first = cutter.cut(piece(text, 0, 21)) // up to "Four "
        assertFalse(first.last().isComplete)
        val second = cutter.cut(piece(text, 21, 30))
        assertEquals(2, second.single().sentence)
        assertTrue(second.single().isComplete)
        val inSentence = first.last().samples.size
        assertEquals(inSentence.toLong(), second.single().words.first().start) // counted from the start of the sentence
    }

    @Test fun `the end of a sentence is known without waiting for the next piece`() {
        assertTrue(PieceCutter(text, sentences, 0).cut(piece(text, 0, 9)).single().isComplete)
    }

    @Test fun `places are those of the whole text after a jump`() {
        val parts = PieceCutter(text, sentences, 1).cut(piece(text, 9, 30, base = 9))
        assertEquals(listOf(1, 2), parts.map { it.sentence })
        assertEquals(9..14, parts[0].words.single().source)
    }

    @Test fun `what cannot be spoken is complete and silent`() {
        val text = "Hi. *** 🙂. Yes."
        val sentences = listOf(0..3, 4..11, 12..15)
        val cutter = PieceCutter(text, sentences, 0)
        val all = Piece(FloatArray(480) { 0.5f }, listOf(Word(0..2, 0, 240), Word(12..15, 240, 480)))
        val parts = cutter.cut(all)
        assertEquals(listOf(0, 1, 2), parts.map { it.sentence })
        assertEquals(0, parts[1].samples.size)
        assertEquals(emptyList<Part>(), cutter.end())
        val nothing = PieceCutter("***", listOf(0..2), 0).end().single()
        assertTrue(nothing.isComplete && nothing.samples.isEmpty())
    }
}
