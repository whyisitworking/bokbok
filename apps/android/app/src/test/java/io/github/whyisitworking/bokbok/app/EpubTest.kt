package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.books.ReadFile
import io.github.whyisitworking.bokbok.app.books.readEpub
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class EpubTest {
    @get:Rule val folder = TemporaryFolder()
    private fun epub(vararg files: Pair<String, String>): File = folder.newFile().also { file ->
        ZipOutputStream(file.outputStream()).use { zip ->
            for ((name, text) in files) { zip.putNextEntry(ZipEntry(name)); zip.write(text.toByteArray()); zip.closeEntry() }
        }
    }
    private val container = "META-INF/container.xml" to """<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
        <rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>"""
    private fun opf(items: String, spine: String) = "OEBPS/book.opf" to """<package xmlns="http://www.idpf.org/2007/opf"
        xmlns:dc="http://purl.org/dc/elements/1.1/"><metadata><dc:title>Alice in Wonderland</dc:title></metadata>
        <manifest>$items</manifest><spine toc="ncx">$spine</spine></package>"""
    private val nav = "OEBPS/nav.xhtml" to """<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc"><ol>
        <li><a href="text%201.xhtml#c1">Down the Rabbit-Hole</a></li><li><a href="text%201.xhtml#c2">The Pool of Tears</a></li>
        <li><a href="two.xhtml">A Caucus-Race</a></li></ol></nav></body></html>"""
    private val items = """<item id="n" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/>
        <item id="a" href="text%201.xhtml" media-type="application/xhtml+xml"/>
        <item id="b" href="two.xhtml" media-type="application/xhtml+xml"/>"""
    private val spine = """<itemref idref="n"/><itemref idref="a"/><itemref idref="b"/>"""
    private val one = "OEBPS/text 1.xhtml" to """<html><body><h2 id="c1">Down the Rabbit-Hole</h2>
        <p>Alice was <i>very</i> tired.<span class="pagenum">7</span></p><img alt="A rabbit" src="r.png"/><p>So she
        slept.</p><h2 id="c2">The Pool of Tears</h2><p>Curiouser!</p></body></html>"""
    private val two = "OEBPS/two.xhtml" to "<html><body><p>They ran.</p></body></html>"

    @Test fun `chapters come from the book's own table of contents`() {
        val book = readEpub(epub(container, opf(items, spine), nav, one, two)) as ReadFile.Book
        assertEquals("Alice in Wonderland", book.title)
        assertEquals(listOf("Down the Rabbit-Hole", "The Pool of Tears", "A Caucus-Race"), book.chapters.map { it.title })
        // The title once, then the text without page numbers and pictures.
        assertEquals("Down the Rabbit-Hole\n\nAlice was very tired.\n\nSo she slept.", book.chapters[0].text)
        assertEquals("A Caucus-Race\n\nThey ran.", book.chapters[2].text)
    }

    @Test fun `an older book has its contents in another file`() {
        val ncx = "OEBPS/toc.ncx" to """<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap><navPoint><navLabel><text>One</text>
            </navLabel><content src="two.xhtml"/></navPoint></navMap></ncx>"""
        val old = """<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/><item id="b" href="two.xhtml" media-type="application/xhtml+xml"/>"""
        val book = readEpub(epub(container, opf(old, """<itemref idref="b"/>"""), ncx, two)) as ReadFile.Book
        assertEquals(listOf("One"), book.chapters.map { it.title })
    }

    @Test fun `without contents every file is a chapter`() {
        val book = readEpub(epub(container, opf(items.lines().drop(1).joinToString(""), """<itemref idref="a"/><itemref idref="b"/>"""), one, two)) as ReadFile.Book
        assertEquals(listOf("Down the Rabbit-Hole", "2"), book.chapters.map { it.title })
    }

    @Test fun `broken and protected books say so`() {
        val locked = "META-INF/encryption.xml" to """<encryption xmlns:enc="http://www.w3.org/2001/04/xmlenc#"><enc:EncryptedData>
            <enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/></enc:EncryptedData></encryption>"""
        assertEquals(ReadFile.Locked, readEpub(epub(container, opf(items, spine), nav, one, two, locked)))
        assertEquals(ReadFile.Unreadable, readEpub(epub("something" to "else")))
        assertEquals(ReadFile.Unreadable, readEpub(folder.newFile().apply { writeText("PK and then nothing") }))
        val half = epub(container, opf(items, spine), nav, one) // a chapter is missing
        assertEquals(2, (readEpub(half) as ReadFile.Book).chapters.size)
    }
}
