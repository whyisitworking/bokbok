package io.github.whyisitworking.bokbok.app

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Test

class TokensTest {
    @Test fun `sizes and colours come only from the tokens`() {
        val number = Regex("""\b(?!0\.dp)\d+(\.\d+)?f?\.(dp|sp|em)\b|\bColor\(0x""")
        val found = File("src/main/java").walk()
            .filter { it.extension == "kt" && it.name !in listOf("Tokens.kt", "Theme.kt") }
            .flatMap { file -> file.readLines().mapIndexedNotNull { i, line -> "${file.name}:${i + 1}".takeIf { number in line } } }
            .toList()
        assertEquals(emptyList<String>(), found)
    }
}
