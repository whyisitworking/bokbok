package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.text.sentenceAt
import io.github.whyisitworking.bokbok.app.text.splitSentences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SentencesTest {
    private fun split(text: String) = splitSentences(text).map { text.substring(it) }

    @Test fun `sentences end at marks and lines`() {
        assertEquals(listOf("One. ", "Two! ", "“Three?” ", "Four"), split("One. Two! “Three?” Four"))
        assertEquals(listOf("A title\n\n", "Then text. ", "More."), split("A title\n\nThen text. More."))
    }

    @Test fun `a point inside a sentence does not end it`() {
        assertEquals(1, split("Dr. Smith paid 3.50 to J. Doe, e.g. for tea.").size)
        assertEquals(1, split("It said wait... and then nothing").size)
    }

    @Test fun `they cover the text without gaps`() {
        val text = "  First one. Second…\n\n\n Third (really!) one?! 🙂 Fourth"
        assertEquals(text, split(text).joinToString(""))
        assertEquals(emptyList<IntRange>(), splitSentences(" \n "))
    }

    @Test fun `a transcript without punctuation is still cut`() {
        val text = "and then we went on to the next one ".repeat(300)
        val parts = split(text)
        assertEquals(text, parts.joinToString(""))
        assertTrue(parts.all { it.length <= 401 && (it.last() == ' ') })
    }

    @Test fun `finds the sentence of a place`() {
        val sentences = splitSentences("One. Two. Three.")
        assertEquals(listOf(0, 0, 1, 2, 2), listOf(0, 4, 5, 10, 999).map { sentences.sentenceAt(it) })
    }
}
