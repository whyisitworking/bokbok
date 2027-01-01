package io.github.whyisitworking.bokbok.app.books

import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.Charset

/** The text of a plain text file, or null when the bytes are not text. */
fun decodeText(bytes: ByteArray): String? {
    fun startsWith(vararg mark: Int) = bytes.size >= mark.size && mark.indices.all { bytes[it] == mark[it].toByte() }
    fun after(mark: Int, charset: Charset) = String(bytes, mark, bytes.size - mark, charset)
    val text = when {
        startsWith(0xEF, 0xBB, 0xBF) -> after(3, Charsets.UTF_8)
        startsWith(0xFF, 0xFE) -> after(2, Charsets.UTF_16LE)
        startsWith(0xFE, 0xFF) -> after(2, Charsets.UTF_16BE)
        (0 until minOf(bytes.size, 8000)).any { bytes[it] == 0.toByte() } -> return null
        else -> try {
            // A new decoder reports bad bytes and does not replace them.
            Charsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(bytes)).toString()
        } catch (_: CharacterCodingException) {
            String(bytes, Charset.forName("windows-1252"))
        }
    }
    return text.replace("\r\n", "\n").replace('\r', '\n')
}

internal fun String.hasWords() = any { it.isLetterOrDigit() }
