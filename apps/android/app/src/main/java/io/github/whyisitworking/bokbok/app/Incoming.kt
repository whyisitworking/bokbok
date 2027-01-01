package io.github.whyisitworking.bokbok.app

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File
import java.io.IOException
import java.io.InputStream
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** What another app sends. */
sealed interface Incoming {
    class Text(val text: String, val playsAtOnce: Boolean) : Incoming
    class File(val uri: Uri) : Incoming
}

/** Pure, for the test. Null if there is nothing in it. */
fun incoming(action: String?, processText: CharSequence?, text: CharSequence?, stream: Uri?, data: Uri?): Incoming? {
    fun words(of: CharSequence?, playsAtOnce: Boolean) =
        of?.toString()?.takeIf { it.isNotBlank() }?.let { Incoming.Text(it, playsAtOnce) }
    return when (action) {
        Intent.ACTION_PROCESS_TEXT -> words(processText, playsAtOnce = true)
        // A shared file can bring a caption along: the file is what was meant.
        Intent.ACTION_SEND -> stream?.let { Incoming.File(it) } ?: words(text, playsAtOnce = false)
        Intent.ACTION_VIEW -> data?.let { Incoming.File(it) }
        else -> null
    }
}

/** Copies it into the cache and gives its name. Also for the file picker. Throws `IOException`. */
suspend fun copyIn(context: Context, uri: Uri): Pair<File, String> = withContext(Dispatchers.IO) {
    val name = nameOf(context, uri)
    keep(context, openShared(context, uri)) to name
}

internal fun nameOf(context: Context, uri: Uri): String {
    val shown = try {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { if (it.moveToFirst()) it.getString(0) else null }
    } catch (_: RuntimeException) {
        null // another app's provider can fail in its own ways
    }
    return shown ?: uri.lastPathSegment?.substringAfterLast('/').orEmpty()
}

internal fun openShared(context: Context, uri: Uri): InputStream {
    // Another app could name one of Bokbok's own private files with a file: address.
    if (uri.scheme != "content") throw IOException("Not a shared file")
    return try {
        context.contentResolver.openInputStream(uri)
    } catch (e: RuntimeException) {
        throw IOException(e)
    } ?: throw IOException("Nothing to read")
}

/** Closes [stream]. The copy gets a name of its own: the sender's could lead out of the folder. */
internal fun keep(context: Context, stream: InputStream): File = stream.use { input ->
    val folder = File(context.cacheDir, "incoming").apply { mkdirs() }
    val copy = File.createTempFile("file", null, folder)
    try {
        copy.outputStream().use { input.copyTo(it) }
    } catch (e: IOException) {
        copy.delete()
        throw e
    }
    copy
}
