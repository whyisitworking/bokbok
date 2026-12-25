package io.github.whyisitworking.bokbok

/** A text as the library gets it, and the way back from its bytes to the places in [text]. */
internal class SentText(private val text: String) {
    /** C would take a zero for the end, so there is none. Half a surrogate pair becomes a question mark. */
    val utf8: ByteArray = text.replace("\u0000", "").toByteArray()

    /** The place where the latest source begins. Usually the next one is not far. */
    private var index = 0
    private var offset = 0

    /** Where the bytes from [start] until [end] come from. */
    fun source(start: Int, end: Int): IntRange {
        if (start < offset) {
            index = 0
            offset = 0
        }
        index = walk(start)
        while (index < text.length && text[index] == '\u0000') index++
        offset = start
        return index until walk(end)
    }

    /** The place in the text at which the byte [target] begins, looking from [index] on. */
    private fun walk(target: Int): Int {
        var i = index
        var bytes = offset
        while (bytes < target && i < text.length) {
            val char = text[i++]
            bytes += when {
                char == '\u0000' -> 0
                char < '\u0080' -> 1
                char < '\u0800' -> 2
                !char.isSurrogate() -> 3
                else -> {
                    // The other half may come after zeros, which were not sent.
                    var next = i
                    while (next < text.length && text[next] == '\u0000') next++
                    if (char.isHighSurrogate() && next < text.length && text[next].isLowSurrogate()) {
                        i = next + 1
                        4
                    } else {
                        1
                    }
                }
            }
        }
        return i
    }
}
