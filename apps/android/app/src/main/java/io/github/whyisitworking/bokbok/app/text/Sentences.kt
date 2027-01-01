package io.github.whyisitworking.bokbok.app.text

import kotlin.math.roundToInt

private const val LONGEST = 400
private const val MARKS = ".!?…"
private const val CLOSERS = "\"'”’)]»"
private val SHORTENED = setOf("mr", "mrs", "ms", "dr", "prof", "st", "vs", "etc", "e.g", "i.e", "no", "jr", "sr")

/** Where the sentences are. They cover the text without gaps; the space after a sentence belongs to it. Empty if there is only space. */
fun splitSentences(text: String): List<IntRange> {
    val sentences = mutableListOf<IntRange>()
    var start = 0
    // Space before the first word does not end a sentence, nor count towards its length.
    var from = text.indexOfFirst { !it.isWhitespace() }
    if (from < 0) return sentences
    var i = from
    while (i < text.length) {
        var end = 0
        if (text[i] == '\n' || text[i] == '\r') {
            end = i + 1
        } else if (text[i] in MARKS) {
            var after = i + 1
            while (after < text.length && after - from <= LONGEST && (text[after] in MARKS || text[after] in CLOSERS)) after++
            if (after - from <= LONGEST) {
                if (endsSentence(text, i, after)) end = after else i = after - 1
            }
        }
        if (end == 0 && i - from + 1 >= LONGEST) end = cut(text, from, i)
        if (end == 0) {
            i++
            continue
        }
        while (end < text.length && text[end].isWhitespace()) end++
        sentences += start until end
        start = end
        from = end
        i = end
    }
    if (start < text.length) sentences += start until text.length
    return sentences
}

/** Whether the marks from [mark] to [after] end a sentence. */
private fun endsSentence(text: String, mark: Int, after: Int): Boolean {
    if (after < text.length && !text[after].isWhitespace()) return false
    var next = after
    while (next < text.length && text[next].isWhitespace()) next++
    if (next < text.length && text[next].isLowerCase()) return false
    if (text[mark] != '.' || after != mark + 1) return true
    var first = mark
    while (first > 0 && mark - first < 5 && (text[first - 1].isLetter() || text[first - 1] == '.')) first--
    val word = text.substring(first, mark)
    return !(word.length == 1 && word[0].isUpperCase()) && word.lowercase() !in SHORTENED
}

/** Where to cut a sentence that is too long: after a comma or the like, else at a space, else after [last]. */
private fun cut(text: String, from: Int, last: Int): Int {
    var space = 0
    for (i in last downTo from + LONGEST / 2) {
        if (!text[i].isWhitespace()) continue
        if (text[i - 1] in ",;:") return i + 1
        if (space == 0) space = i + 1
    }
    return when {
        space != 0 -> space
        text[last].isHighSurrogate() && text.getOrNull(last + 1)?.isLowSurrogate() == true -> last
        else -> last + 1
    }
}

/** The one that has this place. The last one for a place behind the end. */
fun List<IntRange>.sentenceAt(place: Int): Int {
    val found = binarySearch { if (it.first > place) 1 else if (it.last < place) -1 else 0 }
    return if (found >= 0) found else (-found - 2).coerceAtLeast(0)
}

const val CHARACTERS_PER_SECOND = 15f

/** At least 1 for any text. */
fun estimatedSeconds(characters: Int, speed: Float = 1f): Int =
    (characters / (CHARACTERS_PER_SECOND * speed)).roundToInt().coerceAtLeast(1)
