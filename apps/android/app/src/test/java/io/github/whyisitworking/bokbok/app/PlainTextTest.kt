package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.books.decodeText
import java.nio.charset.Charset
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class PlainTextTest {
    @Test fun `reads the usual encodings`() {
        assertEquals("Café", decodeText("Café".toByteArray()))
        assertEquals("Café", decodeText("Café".toByteArray(Charset.forName("windows-1252"))))
        assertEquals("Café", decodeText(byteArrayOf(-17, -69, -65) + "Café".toByteArray()))
        assertEquals("Café", decodeText("\uFEFFCafé".toByteArray(Charsets.UTF_16LE)))
        assertNull(decodeText(byteArrayOf(1, 0, 0, 7, 0)))
    }
}
