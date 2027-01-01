package io.github.whyisitworking.bokbok.app.save

import android.content.ContentValues
import android.content.Context
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import androidx.annotation.RequiresApi
import java.io.File
import java.io.IOException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

private const val FOLDER = "Bokbok"

/** Download/Bokbok. */
class DownloadFolder(private val context: Context) {
    /** Nobody sees it before [Target.show]. */
    fun create(name: String, extension: String): Target {
        val type = when (extension) {
            "m4a" -> "audio/mp4"
            "wav" -> "audio/x-wav"
            "srt" -> "application/x-subrip"
            else -> throw IllegalArgumentException(extension)
        }
        return if (Build.VERSION.SDK_INT >= 29) inMediaStore(name, extension, type) else inPublicFolder(name, extension, type)
    }

    /** [name], or it with a number, so that this app has no file of that name with any of the [extensions]. */
    fun freeName(name: String, extensions: List<String>): String {
        val taken = if (Build.VERSION.SDK_INT >= 29) namesInMediaStore() else namesInPublicFolder()
        return freeName(name, extensions) { file -> taken.any { it.equals(file, ignoreCase = true) } }
    }

    @RequiresApi(29)
    private fun namesInMediaStore(): List<String> = context.contentResolver.query(
        MediaStore.Downloads.EXTERNAL_CONTENT_URI,
        arrayOf(MediaStore.MediaColumns.DISPLAY_NAME),
        "${MediaStore.MediaColumns.RELATIVE_PATH} = ?",
        arrayOf("${Environment.DIRECTORY_DOWNLOADS}/$FOLDER/"),
        null,
    )?.use { rows -> generateSequence { if (rows.moveToNext()) rows.getString(0) else null }.toList() }.orEmpty()

    private fun namesInPublicFolder(): List<String> = publicFolder().list()?.toList().orEmpty()

    @Suppress("DEPRECATION")
    private fun publicFolder() =
        File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), FOLDER)

    interface Target {
        val file: ParcelFileDescriptor
        /** Without the extension. Android may have added a number. */
        val name: String
        /** Closes the file, makes it visible, and returns its `content:` address, which other apps can open. */
        fun show(): String
        /** Leaves nothing behind. */
        fun delete()
    }

    @RequiresApi(29)
    private fun inMediaStore(name: String, extension: String, type: String): Target {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, "$name.$extension")
            put(MediaStore.MediaColumns.MIME_TYPE, type)
            put(MediaStore.MediaColumns.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/$FOLDER")
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val uri: Uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("No file in Download")
        val descriptor = try {
            resolver.openFileDescriptor(uri, "rw") ?: throw IOException("No file in Download")
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
        return object : Target {
            override val file = descriptor

            // Asked each time: the number can be added as late as when the file is shown.
            override val name: String
                get() = resolver.query(uri, arrayOf(MediaStore.MediaColumns.DISPLAY_NAME), null, null, null)
                    ?.use { if (it.moveToFirst()) it.getString(0) else null }
                    ?.removeSuffix(".$extension") ?: name

            override fun show(): String {
                file.close()
                resolver.update(uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null)
                return uri.toString()
            }

            override fun delete() {
                file.close()
                resolver.delete(uri, null, null)
            }
        }
    }

    /** Before Android 10, with the permission to write, which the page asks for. */
    private fun inPublicFolder(name: String, extension: String, type: String): Target {
        val folder = publicFolder()
        if (!folder.isDirectory && !folder.mkdirs()) throw IOException("No folder in Download")
        var number = 0
        var free = name
        var part: File
        while (true) {
            part = File(folder, ".$free.$extension.part")
            if (!File(folder, "$free.$extension").exists() && part.createNewFile()) break
            free = "$name (${++number})"
        }
        val descriptor = ParcelFileDescriptor.open(part, ParcelFileDescriptor.MODE_READ_WRITE)
        return object : Target {
            override val file = descriptor
            override val name = free

            override fun show(): String {
                file.close()
                val shown = File(folder, "$free.$extension")
                if (!part.renameTo(shown)) throw IOException("Cannot name $shown")
                val scanned = CountDownLatch(1)
                var address: Uri? = null
                MediaScannerConnection.scanFile(context, arrayOf(shown.path), arrayOf(type)) { _, uri ->
                    address = uri
                    scanned.countDown()
                }
                scanned.await(5, TimeUnit.SECONDS)
                return address?.toString() ?: throw IOException("Android did not take $shown")
            }

            override fun delete() {
                file.close()
                part.delete()
            }
        }
    }
}

/** The first of "name", "name (1)", … that no file has with any of the [extensions]. */
internal fun freeName(name: String, extensions: List<String>, taken: (String) -> Boolean): String =
    generateSequence(0) { it + 1 }
        .map { if (it == 0) name else "$name ($it)" }
        .first { free -> extensions.none { taken("$free.$it") } }
