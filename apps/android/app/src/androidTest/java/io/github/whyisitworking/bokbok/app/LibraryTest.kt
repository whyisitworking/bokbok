package io.github.whyisitworking.bokbok.app

import androidx.test.platform.app.InstrumentationRegistry
import io.github.whyisitworking.bokbok.app.books.BookChapter
import io.github.whyisitworking.bokbok.app.data.StoredLibrary
import io.github.whyisitworking.bokbok.app.data.openDatabase
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class LibraryTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private var time = 1000L
    private val library = StoredLibrary(context, openDatabase(context, null)) { time++ }

    @Test fun keepsTheNewestFirst() = runBlocking {
        val first = library.addText("First text.\nSecond line"); val second = library.addText("Another")
        assertEquals(listOf(second, first), library.recent.first().map { it.id })
        assertEquals("First text. Second line", library.find(first)!!.title)
        library.setText(first, "Changed")
        assertEquals(first, library.recent.first().first().id)
        assertEquals("Changed", library.text(first))
    }

    @Test fun opensAVeryLongText() = runBlocking {
        val text = "Ein sehr langer Text 🙂. ".repeat(80_000) // more than a database row can give back
        assertEquals(text, library.text(library.addText(text)))
    }

    @Test fun keepsThePlaceInABook() = runBlocking {
        val id = library.addBook("Alice", listOf(BookChapter("One", "Text one"), BookChapter("Two", "Text two")))
        library.update(id) { it.copy(chapter = 1, sentence = 7, voice = "KOKORO/af_heart", speed = 1.2f) }
        val item = library.find(id)!!
        assertEquals(listOf(1, 7), listOf(item.chapter, item.sentence))
        assertEquals("KOKORO/af_heart", item.voice)
        assertEquals("Text two", library.text(id, 1))
        assertEquals(listOf("One", "Two"), library.chapters(id).map { it.title })
    }

    @Test fun aBookOpenedAgainKeepsItsPlace() = runBlocking {
        val chapters = listOf(BookChapter("One", "Text one"), BookChapter("Two", "Text two"))
        val id = library.addBook("Alice", chapters)
        library.update(id) { it.copy(chapter = 1, sentence = 7) }
        val other = library.addText("Later"); library.remove(id)
        assertEquals(id, library.addBook("Alice", chapters))
        assertEquals(listOf(id, other), library.recent.first().map { it.id })
        assertEquals(7, library.find(id)!!.sentence)
    }

    @Test fun removingCanBeUndone() = runBlocking {
        val id = library.addText("Keep me"); val gone = library.addText("Not me")
        library.remove(id); library.remove(gone)
        assertTrue(library.recent.first().none { it.id in listOf(id, gone) })
        library.restore(id); library.forgetRemoved()
        assertEquals("Keep me", library.text(id))
        assertNull(library.find(gone))
    }
}
