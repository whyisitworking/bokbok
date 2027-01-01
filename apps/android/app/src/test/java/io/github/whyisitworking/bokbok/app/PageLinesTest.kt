package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.books.joinPages
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PageLinesTest {
    @Test fun `headers and page numbers go, broken lines come together`() {
        val pages = listOf("apple", "bread", "candy", "dough", "honey").mapIndexed { i, thing ->
            listOf("ALICE IN WONDERLAND", "The $thing was consid-", "ered by her, as well as", "she could, to be $thing.", "${i + 1}")
        }
        assertEquals("The candy was considered by her, as well as she could, to be candy.", joinPages(pages)[2])
    }

    @Test fun `a short last line ends a paragraph`() {
        val page = listOf("This is the first long line of a paragraph and", "it ends here.", "This is the next paragraph, which is long too,", "and goes on.")
        assertEquals(2, joinPages(listOf(page)).single().split("\n\n").size)
    }

    @Test fun `a line that is repeated only on two pages stays`() {
        assertTrue("Yes." in joinPages(List(2) { listOf("Yes.", "Some words here that differ $it.") })[0])
    }
}
