package io.github.whyisitworking.bokbok.download

import android.content.Context
import io.github.whyisitworking.bokbok.BokbokException
import io.github.whyisitworking.bokbok.ChatterboxCloningFiles
import io.github.whyisitworking.bokbok.makeVoice
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.ConcurrentHashMap

/**
 * What makes voices from recordings, with [makeVoice]. Only for that: Chatterbox Nano speaks without it, also with a voice
 * that was made before.
 */
public object ChatterboxCloning {
    /** The size of the file in bytes: 268 MB. */
    public val downloadSize: Long get() = RELEASED_CLONING_FILES.getValue(this).sumOf { it.size }

    /** Whether the file has been downloaded completely. As for a `BokbokModel`. */
    public fun isDownloaded(context: Context): Boolean = store(context).isDownloaded(this)

    /**
     * Downloads the file, unless it is already there, and returns where it is. All else is as for a `BokbokModel`: nothing
     * is ever downloaded without this call, the file is checked before it is used, and a download that ended early goes on
     * where it stopped.
     *
     * @param source The folder with the file: by default one on Hugging Face, at a fixed revision.
     * @param onProgress Is called often, on a background thread.
     * @throws BokbokException.Download Also when there is not enough free space.
     * @throws CancellationException Also after [deleteDownload].
     */
    public suspend fun download(
        context: Context, source: String = DEFAULT_CLONING_SOURCE, onProgress: (DownloadProgress) -> Unit = {},
    ): ChatterboxCloningFiles = withContext(Dispatchers.IO) { store(context) }.download(this, source, onProgress)

    /**
     * Deletes what has been downloaded. The voices that were made stay. A download that is under way ends with
     * [CancellationException].
     *
     * @throws BokbokException.Storage If the file cannot be deleted.
     */
    public suspend fun deleteDownload(context: Context): Unit =
        withContext(Dispatchers.IO) { store(context) }.deleteDownload(this)
}

/** One for each folder, since a store knows the downloads that are under way. */
private val stores = ConcurrentHashMap<File, ModelStore<ChatterboxCloning, ChatterboxCloningFiles>>()

private fun store(context: Context) = cloningStore(context.noBackupFilesDir)

/** In the app's [folder] for files without a backup. */
internal fun cloningStore(folder: File): ModelStore<ChatterboxCloning, ChatterboxCloningFiles> =
    stores.computeIfAbsent(File(folder, "bokbok-chatterbox-cloning")) {
        ModelStore(it, CLONING_REVISION, RELEASED_CLONING_FILES, ::cloningFiles)
    }

@Suppress("UNUSED_PARAMETER") // there is only one
internal fun cloningFiles(folder: File, cloning: ChatterboxCloning) =
    ChatterboxCloningFiles(File(folder, "chatterbox_nano_clone.ktw"))
