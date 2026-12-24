package io.github.whyisitworking.kittenoxide

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

class SentTextTest {
    /** The source of each of [parts], when the library says where the bytes of each are. */
    private fun sources(vararg parts: String): List<String> {
        val text = parts.joinToString("")
        val sent = SentText(text)
        var end = 0
        return parts.map {
            val start = end
            end += it.replace("\u0000", "").toByteArray().size
            text.substring(sent.source(start, end))
        }
    }

    private fun assertFound(vararg parts: String) = assertEquals(parts.toList(), sources(*parts))

    @Test fun plainText() = assertFound("It ", "costs", " ", "$5", ".")

    @Test fun charactersOfEveryLength() = assertFound("a", "é", "ß", "猫", "€", "🙂", "👩‍👩‍👧", "z")

    /** The mark is a character of its own, which the text keeps apart from its letter. */
    @Test fun combiningMarks() = assertFound("cafe\u0301", " ", "e", "\u0301", "n\u0303o")

    /** Each of them is sent as one question mark. */
    @Test fun loneSurrogates() {
        assertEquals("a?b", SentText("a\uD83Db").utf8.decodeToString())
        assertFound("a", "\uD83D", "b", "\uDE42", "c", "\uDE42", "\uD83D", "🙂", "\uD83D")
        assertFound("🙂", "\uD83D\uD83D", "🙂", "é")
    }

    /** They are not sent at all. What is on both sides belongs to the words, and they do not. */
    @Test fun zeros() {
        assertArrayEquals("ab".toByteArray(), SentText("\u0000a\u0000b\u0000").utf8)
        val sent = SentText("\u0000one\u0000\u0000 é\u0000t")
        assertEquals(1..3, sent.source(0, 3))
        assertEquals(7..9, sent.source(4, 7))
        // Without the zero, the two halves are an emoji.
        val halves = SentText("a\uD83D\u0000\uDE42b")
        assertArrayEquals("a🙂b".toByteArray(), halves.utf8)
        assertEquals(1..3, halves.source(1, 5))
        assertEquals(4..4, halves.source(5, 6))
    }

    /** "five" and "dollars" have the same source, and so has a word that is in two pieces. */
    @Test fun sameSourceAgainAndBackwards() {
        val sent = SentText("é $5 🙂 end")
        repeat(3) { assertEquals(2..3, sent.source(3, 5)) }
        assertEquals(8..10, sent.source(11, 14))
        assertEquals(0..0, sent.source(0, 2))
        assertEquals(5..6, sent.source(6, 10))
    }

    @Test fun emptySources() {
        assertTrue(SentText("").source(0, 0).isEmpty())
        val sent = SentText("ab")
        assertEquals("", "ab".substring(sent.source(1, 1)))
        assertEquals("", "ab".substring(sent.source(2, 2)))
    }

    /** Whatever the text, with the bytes that Java makes of it as the judge. */
    @Test fun anyText() {
        val random = Random(1)
        val characters = listOf("a", " ", "é", "\u0301", "猫", "🙂", "\uD83D", "\uDE42", "\u0000", "\uFFFF", "\u0080")
        repeat(2000) {
            val text = List(random.nextInt(12)) { characters.random(random) }.joinToString("")
            val sent = SentText(text)
            assertArrayEquals(text.replace("\u0000", "").toByteArray(), sent.utf8)
            // Every place in the text that does not divide a character.
            for (start in 0..text.length) for (end in start..text.length) {
                val before = text.substring(0, start).replace("\u0000", "").toByteArray().size
                val part = text.substring(start, end).replace("\u0000", "")
                val rest = text.substring(end).replace("\u0000", "").toByteArray().size
                val size = part.toByteArray().size
                if (before + size + rest != sent.utf8.size || part.isEmpty()) continue
                val found = text.substring(sent.source(before, before + size))
                assertEquals(part, found.replace("\u0000", ""))
                assertTrue(!found.startsWith('\u0000') && !found.endsWith('\u0000'))
            }
        }
    }

    /** A book, with a source for every word: not from the beginning for each. */
    @Test fun longText() {
        val sentence = "The naïve 🙂 kitten sleeps. "
        val sent = SentText(sentence.repeat(50_000))
        val bytes = sentence.toByteArray().size
        val start = System.nanoTime()
        repeat(50_000) { assertEquals(it * 28 + 4, sent.source(it * bytes + 4, it * bytes + 10).first) }
        val took = (System.nanoTime() - start) / 1_000_000
        assertTrue("$took ms", took < 10_000) // a few ms, or 20 s if it began anew for each
    }
}
