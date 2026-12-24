package io.github.whyisitworking.kittenoxide.download

import android.content.Context
import io.github.whyisitworking.kittenoxide.KittenException
import io.github.whyisitworking.kittenoxide.KittenModel
import io.github.whyisitworking.kittenoxide.KittenModelFiles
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
public val KittenModel.downloadSize: Long get() = RELEASED_FILES.getValue(this).sumOf { it.size }

/**
 * Whether the model has been downloaded completely. Looks at the names and sizes of the files, and does not use the
 * network.
 *
 * It can be false after an update of the app that needs newer files. [download] then decides: it reuses the files that
 * have not changed, and downloads only the others.
 */
public fun KittenModel.isDownloaded(context: Context): Boolean = store(context).isDownloaded(this)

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
 * If opening the model then throws [KittenException.ModelMissing], call this again: [deleteDownload] for another model
 * may have deleted a shared file in between, because it was damaged.
 *
 * @param source The folder with the files: by default one on Hugging Face, at a fixed revision. Name your own server
 * here to host them yourself, by https, or by http if the app allows that. The files must be the same. The server may
 * redirect, but not from http to https.
 * @param onProgress Is called often, on a background thread. It begins with what is already on the device, and falls
 * only if a file has to be started again.
 * @throws KittenException.Download Also when there is not enough free space.
 * @throws CancellationException Also after [deleteDownload].
 */
public suspend fun KittenModel.download(
    context: Context, source: String = DEFAULT_SOURCE, onProgress: (DownloadProgress) -> Unit = {},
): KittenModelFiles = withContext(Dispatchers.IO) { store(context) }.download(this, source, onProgress)

/**
 * Deletes what has been downloaded of the model. The file that all models use stays while another one needs it, unless
 * it is damaged: then [isDownloaded] is false for the others too, and [download] brings that file only.
 *
 * A download of this model that is under way ends with [CancellationException]. An engine that has the model open can
 * go on speaking.
 *
 * @throws KittenException.Storage If a file cannot be deleted or checked. The shared file comes first: if that one is
 * damaged and cannot be deleted, nothing else is.
 */
public suspend fun KittenModel.deleteDownload(context: Context): Unit =
    withContext(Dispatchers.IO) { store(context) }.deleteDownload(this)

private const val REVISION = "8cb18b33b15fb17d4943ba6b1e1ab46e2100ef07"
internal const val DEFAULT_SOURCE = "https://huggingface.co/gareeeb/kitten-oxide/resolve/$REVISION/tts/"

private val frontend =
    ModelFile("en_frontend.ktf", 24_652_160, "6531494be33b3129aa4268a2ec0fe75adca10223af69df591a4562f9157ab3b6")

/** The files of this release. */
internal val RELEASED_FILES = mapOf(
    KittenModel.NANO to listOf(
        ModelFile("nano.ktw", 65_449_024, "1b083d435efea26963fac5d47268d0884ccb86041087e5280be663696a21c62d"),
        ModelFile("nano_en.ktv", 5_222_896, "6a6b697cc80cd8d36c0134b37e32e065cb5cf2749d2df35834a1d07704e5706d"),
        frontend,
    ),
    KittenModel.PICO to listOf(
        ModelFile("pico.ktw", 28_379_328, "587a8f5f975e2e5ea2a5e734d626735a95a903304a3fd513187817e01ea9c006"),
        ModelFile("pico_en.ktv", 2_089_168, "22fef11eda324a9ad05ffb8213c035613f8e8f03081e627f7909728a840eaeed"),
        frontend,
    ),
    KittenModel.MINI to listOf(
        ModelFile("mini.ktw", 324_604_544, "6f77a0df06b50b4fe8a9af51fc26c6226c033ab7ba0af1f4ddec6055ad7eb0c1"),
        ModelFile("mini_en.ktv", 5_745_184, "a921b825b855d099451399af8a682f53e2870298bdff5f80b658013cd15e27a3"),
        frontend,
    ),
    KittenModel.KOKORO to listOf(
        ModelFile("kokoro.ktw", 324_604_736, "09ff7d780c2ada4c4e2ee495937239f2ac268c00b8e16659523b7dd66488b630"),
        ModelFile("kokoro_en.ktv", 14_681_424, "98e7822b8f9b39fd96a39532ad9fb72858a62b93b2cc797228c7d2ff69d02ca0"),
        frontend,
    ),
)

/** One for each folder, since a store knows the downloads that are under way. */
private val stores = ConcurrentHashMap<File, ModelStore>()

private fun store(context: Context) =
    stores.computeIfAbsent(File(context.noBackupFilesDir, "kitten-oxide")) { ModelStore(it, REVISION, RELEASED_FILES) }
