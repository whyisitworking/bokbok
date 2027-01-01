package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.play.MadeSound
import io.github.whyisitworking.bokbok.app.save.captions
import io.github.whyisitworking.bokbok.app.voice.Word
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CaptionsTest {
    /** One sentence per string, one tenth of a second per character, half a second of silence after each. */
    private class Sound(private val text: String, private val list: List<IntRange>) : MadeSound {
        override val sentences = list.size
        override fun size(sentence: Int) = (list[sentence].count() * 2400) + 12_000
        override fun read(sentence: Int, from: Int, into: ShortArray) = 0
        override fun words(sentence: Int) = Regex("\\S+").findAll(text.substring(list[sentence])).map {
            val start = list[sentence].first + it.range.first
            Word(start..start + it.value.length - 1, it.range.first * 2400L, (it.range.last + 1) * 2400L)
        }.toList()
    }
    private fun make(vararg sentences: String): String {
        val text = sentences.joinToString("")
        var at = 0
        return captions(text, Sound(text, sentences.map { (at until at + it.length).also { r -> at = r.last + 1 } }))
    }

    @Test fun `times go on from sentence to sentence`() {
        assertEquals("1\n00:00:00,000 --> 00:00:01,200\nHello there.\n\n2\n00:00:01,800 --> 00:00:03,100\nIt is me too.\n",
            make("Hello there. ", "It is me too."))
    }

    @Test fun `at most two lines of 42`() {
        val lines = make("Today we are fixing a bike that has not moved in ten years, and then we will see whether the wheels still turn at all.")
            .split("\n\n").flatMap { it.trim().lines().drop(2).also { l -> assertTrue(l.size <= 2) } }
        assertTrue(lines.all { it.length <= 42 })
        assertEquals("ten years,", lines.first { "years" in it }.takeLast(10)) // breaks after the comma
    }

    @Test fun `shows what was written, once`() {
        val text = "It cost $5."
        val sound = object : MadeSound {
            override val sentences = 1
            override fun size(sentence: Int) = 48_000
            override fun read(sentence: Int, from: Int, into: ShortArray) = 0
            override fun words(sentence: Int) = listOf(Word(0..1, 0, 4000), Word(3..6, 4000, 9000), Word(8..10, 9000, 20_000), Word(8..10, 20_000, 40_000))
        }
        assertTrue(captions(text, sound).contains("\nIt cost $5.\n"))
    }

    @Test fun `nothing spoken, no captions`() = assertEquals("", captions("", Sound("", emptyList())))
}
