package io.github.whyisitworking.bokbok.app

import androidx.test.platform.app.InstrumentationRegistry
import com.tom_roush.pdfbox.android.PDFBoxResourceLoader
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.pdmodel.PDPage
import com.tom_roush.pdfbox.pdmodel.PDPageContentStream
import com.tom_roush.pdfbox.pdmodel.encryption.AccessPermission
import com.tom_roush.pdfbox.pdmodel.encryption.StandardProtectionPolicy
import com.tom_roush.pdfbox.pdmodel.font.PDType1Font
import com.tom_roush.pdfbox.pdmodel.interactive.documentnavigation.outline.PDDocumentOutline
import com.tom_roush.pdfbox.pdmodel.interactive.documentnavigation.outline.PDOutlineItem
import io.github.whyisitworking.bokbok.app.books.AndroidFileReader
import io.github.whyisitworking.bokbok.app.books.ReadFile
import java.io.File
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class PdfTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val reader = AndroidFileReader(context)
    /** Makes a PDF. A null page is empty, like a scan. */
    private fun pdf(pages: List<String?>, contents: List<Pair<String, Int>> = emptyList(), password: String? = null): File {
        PDFBoxResourceLoader.init(context)
        val file = File(context.cacheDir, "test.pdf")
        PDDocument().use { document ->
            for (text in pages) {
                val page = PDPage(); document.addPage(page)
                if (text != null) PDPageContentStream(document, page).use {
                    it.beginText(); it.setFont(PDType1Font.HELVETICA, 12f); it.newLineAtOffset(50f, 700f); it.showText(text); it.endText()
                }
            }
            if (contents.isNotEmpty()) document.documentCatalog.documentOutline = PDDocumentOutline().apply {
                for ((title, page) in contents) addLast(PDOutlineItem().apply { this.title = title; setDestination(document.getPage(page)) })
            }
            password?.let { document.protect(StandardProtectionPolicy(it, it, AccessPermission())) }
            document.save(file)
        }
        return file
    }

    @Test fun aShortOneIsAText() = runBlocking {
        val read = reader.read(pdf(listOf("Hello from a page of paper.")), "a.pdf")
        assertEquals("Hello from a page of paper.", (read as ReadFile.Text).text)
    }
    @Test fun aLongOneIsABook() = runBlocking {
        val book = reader.read(pdf(List(45) { "This is what the page says, number $it of all." }), "Long one.pdf") as ReadFile.Book
        assertEquals("Long one", book.title)
        assertEquals(listOf("Pages 1 to 20", "Pages 21 to 40", "Pages 41 to 45"), book.chapters.map { it.title })
    }
    @Test fun contentsMakeChapters() = runBlocking {
        val book = reader.read(pdf(List(4) { "Text of the page with number $it." }, listOf("First" to 0, "Second" to 2)), "b.pdf") as ReadFile.Book
        assertEquals(listOf("First", "Second"), book.chapters.map { it.title })
        assertTrue("number 3" in book.chapters[1].text && "number 1" !in book.chapters[1].text)
    }
    @Test fun scansAndLockedOnesSaySo() = runBlocking {
        assertEquals(ReadFile.NoText, reader.read(pdf(List(3) { null }), "scan.pdf"))
        assertEquals(ReadFile.Locked, reader.read(pdf(listOf("Secret words are here."), password = "x"), "locked.pdf"))
        val broken = File(context.cacheDir, "broken.pdf").apply { writeText("%PDF-1.4 and then nothing") }
        assertEquals(ReadFile.Unreadable, reader.read(broken, "broken.pdf"))
    }
}
