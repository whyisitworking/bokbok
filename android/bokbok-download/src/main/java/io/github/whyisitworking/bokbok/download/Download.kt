package io.github.whyisitworking.bokbok.download

import android.content.Context
import io.github.whyisitworking.bokbok.BokbokException
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.BokbokModelFiles
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.ConcurrentHashMap

/**
 * How far a download is, in bytes.
 *
 * @property received With what was already on the device.
 * @property total The size of the whole model.
 */
@ConsistentCopyVisibility
public data class DownloadProgress internal constructor(val received: Long, val total: Long) {
    /** 0 to 1. */
    val fraction: Float get() = if (total > 0) (received.toDouble() / total).toFloat() else 1f
}

/**
 * The size of the model in bytes: 95 MB for nano, 55 MB for pico, 355 MB for mini, 364 MB for Kokoro. 25 MB of each are
 * a file that all of them use, which is downloaded once.
 */
public val BokbokModel.downloadSize: Long get() = RELEASED_FILES.getValue(this).sumOf { it.size }

/**
 * Whether the model has been downloaded completely. Looks at the names and sizes of the files, and does not use the
 * network.
 *
 * It can be false after an update of the app that needs newer files. [download] then decides: it reuses the files that
 * have not changed, and downloads only the others.
 */
public fun BokbokModel.isDownloaded(context: Context): Boolean = store(context).isDownloaded(this)

/**
 * Downloads the model, unless it is already there, and returns where it is.
 *
 * Nothing is ever downloaded without this call. A model is large, see [downloadSize]: ask the user first if they may be
 * on mobile data. The server at [source] sees the user's IP address. Apart from what every request of the app says,
 * nothing about the app or the user is sent.
 *
 * Every file is checked before it is used. The files go to the app's folder for files without a backup. If the download
 * fails or is cancelled, the next call goes on where it stopped. It does not outlive the app's process: for a download
 * in the background, call this from WorkManager.
 *
 * Several calls at once share one download. It uses the source of the first, and ends when all of them have been
 * cancelled. If it fails, it fails for all of them. Apps with several processes must download in one of them only.
 *
 * If opening the model then throws [BokbokException.ModelMissing], call this again: [deleteDownload], also for another
 * model, may have deleted a file in between.
 *
 * @param source The folder with the files: by default one on Hugging Face, at a fixed revision. Name your own server
 * here to host them yourself, by https, or by http if the app allows that. The files must be the same. The server may
 * redirect, but not from http to https.
 * @param onProgress Is called often, on a background thread. It begins with what is already on the device, and falls
 * only if a file has to be started again.
 * @throws BokbokException.Download Also when there is not enough free space.
 * @throws CancellationException Also after [deleteDownload].
 */
public suspend fun BokbokModel.download(
    context: Context, source: String = DEFAULT_SOURCE, onProgress: (DownloadProgress) -> Unit = {},
): BokbokModelFiles = withContext(Dispatchers.IO) { store(context) }.download(this, source, onProgress)

/**
 * Deletes what has been downloaded of the model. The file that all models use stays while another one needs it, unless
 * it is damaged: then [isDownloaded] is false for the others too, and [download] brings that file only.
 *
 * A download of this model that is under way ends with [CancellationException]. An engine that has the model open can
 * go on speaking.
 *
 * @throws BokbokException.Storage If a file cannot be deleted. The shared file comes first: if that one is damaged and
 * cannot be deleted, nothing else is.
 */
public suspend fun BokbokModel.deleteDownload(context: Context): Unit =
    withContext(Dispatchers.IO) { store(context) }.deleteDownload(this)

/** One for each folder, since a store knows the downloads that are under way. */
private val stores = ConcurrentHashMap<File, ModelStore<BokbokModel, BokbokModelFiles>>()

private fun store(context: Context) = store(context.noBackupFilesDir)

/** In the app's [folder] for files without a backup. */
internal fun store(folder: File): ModelStore<BokbokModel, BokbokModelFiles> =
    stores.computeIfAbsent(File(folder, "bokbok")) { ModelStore(it, REVISION, RELEASED_FILES, ::modelFiles) }

internal fun modelFiles(folder: File, model: BokbokModel) = BokbokModelFiles(File(folder, model.name.lowercase()))
