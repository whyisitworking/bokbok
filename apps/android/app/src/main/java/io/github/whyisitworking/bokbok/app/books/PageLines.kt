package io.github.whyisitworking.bokbok.app.books

private val roman = Regex("M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
private val digit = Regex("\\d")
private val space = Regex("[\\s\\u00a0]+")
private const val ENDS = ".!?:”\""

private fun isNumber(line: String) = line.all { it.isDigit() } ||
    ((line == line.lowercase() || line == line.uppercase()) && roman.matches(line.uppercase()))

private fun edges(lines: List<String>) = lines.indices.filter { it < 2 || it >= lines.size - 2 }

private fun hyphenated(line: String, next: String) =
    line.length > 1 && line.endsWith('-') && line[line.length - 2].isLetter() && next.first().isLowerCase()

/** Takes headers and page numbers off, and joins the broken lines of each page. */
fun joinPages(pages: List<List<String>>): List<String> {
    val trimmed = pages.map { page -> page.map { it.replace(space, " ").trim() }.filter { it.isNotEmpty() } }
    // How many pages have this line at their top or bottom, whatever its number is.
    val seen = HashMap<String, Int>()
    for (lines in trimmed) {
        for (key in edges(lines).map { lines[it].replace(digit, "#") }.toSet()) seen.merge(key, 1, Int::plus)
    }
    fun repeated(line: String): Boolean {
        val count = seen[line.replace(digit, "#")] ?: 0
        return count >= 3 && count * 5 >= trimmed.size * 2
    }
    return trimmed.map { lines ->
        if (lines.size < 2) return@map lines.joinToString("")
        val drop = edges(lines).filter { isNumber(lines[it]) || repeated(lines[it]) }.toSet()
        join(lines.filterIndexed { i, _ -> i !in drop })
    }
}

private fun join(lines: List<String>): String {
    if (lines.isEmpty()) return ""
    val lengths = lines.map { it.length }.sorted()
    val median = (lengths[(lengths.size - 1) / 2] + lengths[lengths.size / 2]) / 2.0
    val text = StringBuilder()
    for ((i, line) in lines.withIndex()) {
        val next = lines.getOrNull(i + 1)
        when {
            next == null -> text.append(line)
            hyphenated(line, next) -> text.append(line, 0, line.length - 1)
            line.last() in ENDS && line.length < 0.7 * median -> text.append(line).append("\n\n")
            else -> text.append(line).append(' ')
        }
    }
    return text.toString()
}

/** Puts clean pages one after the other, so that a sentence which goes over a page is not cut. */
internal fun joinSheets(pages: List<String>): String {
    val text = StringBuilder()
    for (page in pages) {
        if (page.isEmpty()) continue
        when {
            text.isEmpty() -> {}
            hyphenated(text.takeLast(2).toString(), page) -> text.setLength(text.length - 1)
            text.last() in ENDS -> text.append("\n\n")
            else -> text.append(' ')
        }
        text.append(page)
    }
    return text.toString()
}
