package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.play.Part
import io.github.whyisitworking.bokbok.app.play.SoundStore
import io.github.whyisitworking.bokbok.app.play.toPcm
import io.github.whyisitworking.bokbok.app.voice.Word
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class SoundStoreTest {
    @get:Rule val folder = TemporaryFolder()
    private fun part(sentence: Int, value: Int, size: Int, complete: Boolean = true) =
        Part(sentence, ShortArray(size) { value.toShort() }, listOf(Word(0..1, 0, 10)), complete)
    private fun SoundStore.all(sentence: Int): List<Short> {
        val into = ShortArray(7); val out = mutableListOf<Short>()
        while (true) { val n = read(sentence, out.size, into); if (n == 0) return out; out += into.take(n) }
    }

    @Test fun `gives back what was put in, in any order`() {
        SoundStore(folder.newFile(), 4).use { store ->
            store.add(part(2, -7, 20)); store.add(part(0, 5, 10, complete = false)); store.add(part(0, 6, 10))
            assertEquals(List(20) { (-7).toShort() }, store.all(2))
            assertEquals(List(10) { 5.toShort() } + List(10) { 6.toShort() }, store.all(0))
            assertEquals(2, store.words(0).size)
            assertEquals(1, store.firstMissing(0)); assertEquals(3, store.firstMissing(2))
        }
    }

    @Test fun `forgets a half sentence, and ignores one that is there already`() {
        SoundStore(folder.newFile(), 2).use { store ->
            store.add(part(0, 1, 10)); store.add(part(0, 9, 10))
            assertEquals(10, store.size(0))
            store.add(part(1, 2, 10, complete = false)); store.dropIncomplete()
            assertEquals(0, store.size(1)); assertEquals(1, store.firstMissing(0))
            store.add(part(1, 3, 5)); assertEquals(List(5) { 3.toShort() }, store.all(1))
        }
    }

    @Test fun `rounds like the library`() {
        assertEquals(listOf<Short>(32767, -32767, 32767, 0, 1), toPcm(floatArrayOf(1f, -1f, 1.5f, 0f, 1f / 32767)).toList())
    }
}
