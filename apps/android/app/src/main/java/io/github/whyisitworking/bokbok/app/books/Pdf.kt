package io.github.whyisitworking.bokbok.app.books

import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.pdmodel.encryption.InvalidPasswordException
import com.tom_roush.pdfbox.text.PDFTextStripper
import java.io.File

private const val PAGES_PER_CHAPTER = 20

/** PdfBox has to be initialised before this is called. */
fun readPdf(file: File, name: String, pagesTitle: (Int, Int) -> String): ReadFile = try {
    PDDocument.load(file).use { read(it, name.substringBeforeLast('.'), pagesTitle) }
} catch (_: InvalidPasswordException) {
    ReadFile.Locked
} catch (_: Exception) {
    ReadFile.Unreadable
} catch (_: OutOfMemoryError) {
    ReadFile.Unreadable
}

private fun read(document: PDDocument, title: String, pagesTitle: (Int, Int) -> String): ReadFile {
    val count = document.numberOfPages
    val stripper = PDFTextStripper()
    var letters = 0L
    val raw = (1..count).map { number ->
        stripper.startPage = number
        stripper.endPage = number
        val text = stripper.getText(document)
        letters += text.count { it.isLetter() }
        text.lines()
    }
    // Scans: hardly anything but pictures.
    if (count == 0 || letters < 20L * count) return ReadFile.NoText
    val pages = joinPages(raw)

    // Where each entry of the contents begins. Of two on one page, the first gets the text.
    val entries = document.documentCatalog.documentOutline?.children()?.toList().orEmpty().mapNotNull { item ->
        val page = item.findDestinationPage(document) ?: return@mapNotNull null
        val index = document.pages.indexOf(page)
        if (index < 0) null else item.title.orEmpty().trim() to index
    }.sortedBy { it.second }.distinctBy { it.second }

    val chapters = mutableListOf<BookChapter>()
    fun chapter(heading: String, from: Int, to: Int) {
        var body = joinSheets(pages.subList(from, to))
        if (body.substringBefore("\n\n").equals(heading, ignoreCase = true)) body = body.substringAfter("\n\n", "")
        if (body.hasWords()) chapters += BookChapter(heading, "$heading\n\n$body")
    }
    when {
        entries.size >= 2 -> {
            val first = entries[0].second
            // As for EPUB: what stands before the contents begin is kept only when there is much of it.
            if (joinSheets(pages.subList(0, first)).length > 500) chapter(title, 0, first)
            for ((i, entry) in entries.withIndex()) {
                val heading = entry.first.ifEmpty { (chapters.size + 1).toString() }
                chapter(heading, entry.second, entries.getOrNull(i + 1)?.second ?: count)
            }
        }
        count > PAGES_PER_CHAPTER -> for (from in 0 until count step PAGES_PER_CHAPTER) {
            val to = minOf(from + PAGES_PER_CHAPTER, count)
            val body = joinSheets(pages.subList(from, to))
            if (body.hasWords()) chapters += BookChapter(pagesTitle(from + 1, to), body)
        }
        else -> {
            val text = joinSheets(pages)
            return if (text.hasWords()) ReadFile.Text(text) else ReadFile.NoText
        }
    }
    return if (chapters.isEmpty()) ReadFile.NoText else ReadFile.Book(title, chapters)
}
