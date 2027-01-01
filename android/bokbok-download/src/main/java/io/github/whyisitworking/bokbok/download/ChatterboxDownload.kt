package io.github.whyisitworking.bokbok.download

import android.content.Context
import io.github.whyisitworking.bokbok.BokbokException
import io.github.whyisitworking.bokbok.ChatterboxModel
import io.github.whyisitworking.bokbok.ChatterboxModelFiles
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.util.concurrent.ConcurrentHashMap

/** The size of the model in bytes: 494 MB for NANO, 769 MB for TURBO. It shares no file with another model. */
public val ChatterboxModel.downloadSize: Long
    get() = (RELEASED_CHATTERBOX_FILES + RELEASED_TURBO_FILES).getValue(this).sumOf { it.size }

private val ChatterboxModel.defaultSource: String
    get() = when (this) {
        ChatterboxModel.NANO -> DEFAULT_CHATTERBOX_SOURCE
        ChatterboxModel.TURBO -> DEFAULT_TURBO_SOURCE
    }

/**
 * Whether the model has been downloaded completely. Looks at the names and sizes of the files, and does not use the
 * network.
 *
 * It can be false after an update of the app that needs newer files. [download] then decides: it reuses the files that
 * have not changed, and downloads only the others.
 */
public fun ChatterboxModel.isDownloaded(context: Context): Boolean = store(context, this).isDownloaded(this)

/**
 * Downloads the model, unless it is already there, and returns where it is. All else is as for a `BokbokModel`: nothing
 * is ever downloaded without this call, every file is checked before it is used, and a download that ended early goes on
 * where it stopped.
 *
 * @param source The folder with the files: by default one on Hugging Face, at a fixed revision of each model.
 * @param onProgress Is called often, on a background thread.
 * @throws BokbokException.Download Also when there is not enough free space.
 * @throws CancellationException Also after [deleteDownload].
 */
public suspend fun ChatterboxModel.download(
    context: Context, source: String = defaultSource, onProgress: (DownloadProgress) -> Unit = {},
): ChatterboxModelFiles =
    withContext(Dispatchers.IO) { store(context, this@download) }.download(this, source, onProgress)

/**
 * Deletes what has been downloaded of the model, and what the engine has prepared of voices. That is in one folder for
 * both models, so what was prepared for the other one goes too. It is only a cache, and is computed again.
 *
 * A download of this model that is under way ends with [CancellationException]. An engine that has the model open can
 * go on speaking.
 *
 * @throws BokbokException.Storage If a file cannot be deleted.
 */
public suspend fun ChatterboxModel.deleteDownload(context: Context): Unit =
    withContext(Dispatchers.IO) {
        deleteWithVoices(context.noBackupFilesDir, store(context, this@deleteDownload))
    }

internal suspend fun ChatterboxModel.deleteWithVoices(
    folder: File, store: ModelStore<ChatterboxModel, ChatterboxModelFiles>,
) {
    store.deleteDownload(this)
    try {
        // Where the engine keeps them, see ChatterboxTts.open.
        File(folder, "bokbok-chatterbox-voices").walkBottomUp().forEach { Files.deleteIfExists(it.toPath()) }
    } catch (e: IOException) {
        throw BokbokException.Storage(e.toString(), e)
    }
}

/** One for each folder, since a store knows the downloads that are under way. */
private val stores = ConcurrentHashMap<File, ModelStore<ChatterboxModel, ChatterboxModelFiles>>()

private fun store(context: Context, model: ChatterboxModel) = chatterboxStore(context.noBackupFilesDir, model)

/**
 * In the app's [folder] for files without a backup. Each model has its own, since a store has one revision and deletes
 * the other folders in it.
 */
internal fun chatterboxStore(folder: File, model: ChatterboxModel): ModelStore<ChatterboxModel, ChatterboxModelFiles> =
    when (model) {
        ChatterboxModel.NANO -> stores.computeIfAbsent(File(folder, "bokbok-chatterbox")) {
            ModelStore(it, CHATTERBOX_REVISION, RELEASED_CHATTERBOX_FILES, ::chatterboxFiles)
        }
        ChatterboxModel.TURBO -> stores.computeIfAbsent(File(folder, "bokbok-chatterbox-turbo")) {
            ModelStore(it, TURBO_REVISION, RELEASED_TURBO_FILES, ::chatterboxFiles)
        }
    }

internal fun chatterboxFiles(folder: File, model: ChatterboxModel) =
    ChatterboxModelFiles(File(folder, "chatterbox_${model.name.lowercase()}"))
