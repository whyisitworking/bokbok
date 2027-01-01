package io.github.whyisitworking.bokbok.app.text

private val WORD = Regex("""[\p{L}'’]+""")

private fun words(list: String) = list.split(' ').toSet()

private val ENGLISH = words(
    "the of and to in is you that it he was for on are as with his they at be this have from or had by not but what all " +
        "were we when your can said there use an each which she do how their if will up other about out many then them " +
        "these so some her would make like him into time has look two more go see no way could people my than first been " +
        "who its now find long down day did get come made may part i a",
)
private val OTHERS = listOf(
    "le la les des une un et est que qui dans pour sur pas plus avec nous vous ce cette il elle je ne du au sont",
    "el la los las de que y en un una por con para es se lo su al como más pero",
    "der die das und ist nicht ein eine zu den von mit sich auf für im dem wir ich sie es auch",
    "o os de que e em um uma para com não por mais é se na da do",
    "il lo la gli di che e un una per con non è sono del della si",
    "de het een en van dat op te zijn niet met voor er aan",
).map(::words)

/** A count of common words. Doubts only what is clearly another language. */
fun looksEnglish(text: String): Boolean {
    var letters = 0
    var foreign = 0
    text.codePoints().forEach {
        if (Character.isLetter(it)) {
            letters++
            if (Character.UnicodeScript.of(it) != Character.UnicodeScript.LATIN) foreign++
        }
    }
    if (foreign * 3 > letters) return false
    val words = WORD.findAll(text).map { it.value.lowercase() }.toList()
    if (words.size < 4) return true
    val english = words.count { it in ENGLISH }
    return OTHERS.none { other -> words.count { it in other } > english }
}
