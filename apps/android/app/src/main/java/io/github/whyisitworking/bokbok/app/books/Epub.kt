package io.github.whyisitworking.bokbok.app.books

import java.io.File
import java.net.URLDecoder
import java.util.zip.ZipFile
import org.jsoup.Jsoup
import org.jsoup.nodes.Document
import org.jsoup.nodes.Element
import org.jsoup.nodes.Node
import org.jsoup.nodes.TextNode
import org.jsoup.parser.Parser
import org.jsoup.select.NodeVisitor

/** These only hide the fonts: the text can be read. */
private val fontOnly = setOf("http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC")
private val blockTags = setOf(
    "p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "section", "article", "tr", "dt", "dd", "pre",
    "figcaption", "br",
)
private val headingTags = setOf("h1", "h2", "h3", "h4", "h5", "h6")
private val skippedTags = setOf("script", "style", "nav", "svg", "img", "head")
private val skippedTypes = setOf("toc", "landmarks", "pagebreak")
private val space = Regex("[\\s\\u00a0]+")

private class Block(val text: String, val heading: Boolean)
private class Page(val path: String, val blocks: List<Block>, val ids: Map<String, Int>)
private class Entry(val title: String, val href: String?, val inside: List<Entry>)
private class Item(val path: String, val type: String, val properties: List<String>)

fun readEpub(file: File): ReadFile = readEpub(file, file.nameWithoutExtension)

/** @param name The title of a book that does not say its own. */
internal fun readEpub(file: File, name: String): ReadFile = try {
    ZipFile(file).use { read(it, name) }
} catch (_: Exception) {
    ReadFile.Unreadable
} catch (_: OutOfMemoryError) {
    ReadFile.Unreadable
}

private fun read(zip: ZipFile, name: String): ReadFile {
    val locked = zip.xml("META-INF/encryption.xml")?.all("EncryptionMethod").orEmpty()
        .any { it.attr("Algorithm") !in fontOnly }
    if (locked) return ReadFile.Locked

    val packagePath = zip.xml("META-INF/container.xml")?.all("rootfile")?.firstOrNull()?.attr("full-path")
        ?: return ReadFile.Unreadable
    val packageFile = zip.xml(packagePath) ?: return ReadFile.Unreadable
    val title = packageFile.all("metadata").firstOrNull()?.all("title")?.firstOrNull()?.text().orEmpty()
        .ifBlank { name }
    val items = packageFile.all("item").associate {
        it.attr("id") to Item(
            resolve(packagePath, it.attr("href")).first,
            it.attr("media-type"),
            it.attr("properties").split(space),
        )
    }
    val nav = items.values.firstOrNull { "nav" in it.properties }
    val ncx = items.values.firstOrNull { it.type == "application/x-dtbncx+xml" }
    val pages = packageFile.all("itemref")
        .filter { it.attr("linear") != "no" }
        .mapNotNull { items[it.attr("idref")] }
        .filter { it.path != nav?.path && it.path != ncx?.path }
        .mapNotNull { item -> zip.html(item.path)?.let { page(item.path, it) } }

    // All blocks of the book in one row, so that a chapter can go over several files.
    val blocks = pages.flatMap { it.blocks }
    val starts = pages.runningFold(0) { sum, page -> sum + page.blocks.size }
    fun places(entries: List<Entry>, contents: String): List<Pair<String, Int>> {
        // A book with one part around everything has its chapters inside.
        var level = entries
        while (level.size == 1 && level[0].inside.isNotEmpty()) level = level[0].inside
        return level.mapNotNull { entry ->
            val (path, id) = resolve(contents, entry.href ?: return@mapNotNull null)
            val i = pages.indexOfFirst { it.path == path }
            if (i < 0) null else entry.title to starts[i] + (pages[i].ids[id] ?: 0)
        }.sortedBy { it.second }
    }
    var entries = nav?.let { item -> zip.html(item.path)?.let { places(navEntries(it), item.path) } }.orEmpty()
    if (entries.isEmpty()) {
        entries = ncx?.let { item -> zip.xml(item.path)?.let { places(ncxEntries(it), item.path) } }.orEmpty()
    }

    val parts = mutableListOf<Pair<String, List<Block>>>()
    if (entries.isEmpty()) {
        for (page in pages) parts += page.blocks.firstOrNull { it.heading }?.text.orEmpty() to page.blocks
    } else {
        val before = blocks.subList(0, entries[0].second)
        if (before.sumOf { it.text.length } > 500) parts += title to before
        for ((i, entry) in entries.withIndex()) {
            val end = entries.getOrNull(i + 1)?.second ?: blocks.size
            parts += entry.first to blocks.subList(entry.second, end)
        }
    }

    val chapters = mutableListOf<BookChapter>()
    for ((own, part) in parts) {
        val repeated = part.firstOrNull()?.text.equals(own, ignoreCase = true)
        val body = if (repeated) part.drop(1) else part
        if (body.none { it.text.hasWords() }) continue
        val heading = own.ifBlank { (chapters.size + 1).toString() }
        chapters += BookChapter(heading, (listOf(heading) + body.map { it.text }).joinToString("\n\n"))
    }
    return if (chapters.isEmpty()) ReadFile.NoText else ReadFile.Book(title, chapters)
}

/** The blocks of one file, and for every id the block where it stands. */
private fun page(path: String, document: Document): Page {
    val blocks = mutableListOf<Block>()
    val ids = HashMap<String, Int>()
    val text = StringBuilder()
    var heading = false
    var skipped: Node? = null
    fun end() {
        val clean = text.toString().replace(space, " ").trim()
        if (clean.isNotEmpty()) blocks += Block(clean, heading)
        text.setLength(0)
        heading = false
    }
    document.traverse(object : NodeVisitor {
        override fun head(node: Node, depth: Int) {
            if (node is Element) {
                val tag = node.normalName()
                val block = skipped == null && tag in blockTags
                if (block) end()
                // An entry of the contents may point at something that is left out.
                if (node.id().isNotEmpty()) ids.putIfAbsent(node.id(), blocks.size)
                if (skipped == null && isSkipped(node)) skipped = node
                if (block && tag in headingTags) heading = true
            } else if (node is TextNode && skipped == null) {
                text.append(node.wholeText)
            }
        }

        override fun tail(node: Node, depth: Int) {
            if (node === skipped) skipped = null
            else if (skipped == null && node is Element && node.normalName() in blockTags) end()
        }
    })
    end()
    return Page(path, blocks, ids)
}

private fun isSkipped(element: Element) = element.normalName() in skippedTags ||
    element.attr("epub:type").split(space).any { it in skippedTypes } ||
    element.className().contains("pagenum")

private fun navEntries(document: Document): List<Entry> {
    fun list(list: Element): List<Entry> = list.children().filter { it.normalName() == "li" }.map { item ->
        val link = item.children().firstOrNull { it.normalName() == "a" && it.hasAttr("href") }
        val inside = item.children().firstOrNull { it.normalName() == "ol" }
        Entry(link?.text().orEmpty(), link?.attr("href"), inside?.let(::list).orEmpty())
    }
    val nav = document.select("nav").firstOrNull { "toc" in it.attr("epub:type").split(space) }
    return nav?.selectFirst("ol")?.let(::list).orEmpty()
}

private fun ncxEntries(document: Document): List<Entry> {
    fun points(parent: Element): List<Entry> = parent.children().filter { it.localName() == "navPoint" }.map { point ->
        val label = point.children().firstOrNull { it.localName() == "navLabel" }?.text().orEmpty()
        val source = point.children().firstOrNull { it.localName() == "content" }?.attr("src")
        Entry(label, source, points(point))
    }
    return document.all("navMap").firstOrNull()?.let(::points).orEmpty()
}

private fun Element.localName() = tagName().substringAfter(':')

private fun Element.all(name: String) = getAllElements().filter { it.localName() == name }

private fun ZipFile.xml(path: String): Document? = parse(path, Parser.xmlParser())

private fun ZipFile.html(path: String): Document? = parse(path, Parser.htmlParser())

private fun ZipFile.parse(path: String, parser: Parser): Document? =
    getEntry(path)?.let { entry -> getInputStream(entry).use { Jsoup.parse(it, null, "", parser) } }

/** The path in the ZIP and the id that [href] names, seen from the file [from]. */
private fun resolve(from: String, href: String): Pair<String, String> {
    fun decode(text: String) = try {
        // A plus is a plus in a path.
        URLDecoder.decode(text.replace("+", "%2B"), "UTF-8")
    } catch (_: IllegalArgumentException) {
        text
    }
    val file = decode(href.substringBefore('#'))
    val parts = from.split('/').toMutableList()
    if (file.isNotEmpty()) {
        parts.removeAt(parts.lastIndex)
        for (part in file.split('/')) {
            when (part) {
                "", "." -> {}
                ".." -> parts.removeLastOrNull()
                else -> parts.add(part)
            }
        }
    }
    return parts.joinToString("/") to decode(href.substringAfter('#', ""))
}
