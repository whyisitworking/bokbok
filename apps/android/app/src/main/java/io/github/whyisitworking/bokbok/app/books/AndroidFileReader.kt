package io.github.whyisitworking.bokbok.app.books

import android.content.Context
import com.tom_roush.pdfbox.android.PDFBoxResourceLoader
import io.github.whyisitworking.bokbok.app.R
import java.io.File
import java.io.IOException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

class AndroidFileReader(context: Context) : FileReader {
    private val context = context.applicationContext
    private val pdfBox by lazy { PDFBoxResourceLoader.init(this.context) }

    override suspend fun read(file: File, name: String): ReadFile = withContext(Dispatchers.IO) {
        try {
            // The first bytes say what it is; a name can be wrong.
            val head = file.inputStream().use { input ->
                val bytes = ByteArray(4)
                String(bytes, 0, input.read(bytes).coerceAtLeast(0), Charsets.ISO_8859_1)
            }
            when {
                head == "%PDF" -> {
                    pdfBox
                    readPdf(file, name) { from, to -> context.getString(R.string.pages, from, to) }
                }
                head.startsWith("PK") -> readEpub(file, name.substringBeforeLast('.'))
                else -> readText(file)
            }
        } catch (_: IOException) {
            ReadFile.Unreadable
        } catch (_: OutOfMemoryError) {
            ReadFile.Unreadable
        }
    }

    private fun readText(file: File): ReadFile {
        val text = decodeText(file.readBytes()) ?: return ReadFile.Unreadable
        return if (text.hasWords()) ReadFile.Text(text) else ReadFile.NoText
    }
}
