package io.github.whyisitworking.bokbok.app.save

private const val LONGEST = 80
private val REFUSED = Regex("[\\\\/:*?\"<>|\\x00-\\x1F\\x7F-\\x9F]")

/** Without what file systems refuse. [fallback] if nothing is left. */
fun cleanFileName(name: String, fallback: String): String {
    val clean = name.replace(REFUSED, " ").replace(Regex("\\s+"), " ").trim(' ', '.')
    val end = if (clean.length > LONGEST && clean[LONGEST - 1].isHighSurrogate()) LONGEST - 1 else LONGEST
    return clean.take(end).trim(' ', '.').ifEmpty { fallback }
}
