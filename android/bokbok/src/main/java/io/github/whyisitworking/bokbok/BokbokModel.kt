package io.github.whyisitworking.bokbok

import android.content.Context
import io.github.whyisitworking.bokbok.BokbokVoice.Accent
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.util.UUID
import kotlin.time.Duration.Companion.milliseconds

/**
 * The models there are. All speak English. Minor versions may add models, so a `when` needs an `else`.
 *
 * [NANO] and [PICO] are fast enough on the CPU. [MINI] and [KOKORO] need about eight times the computing of nano, so
 * open them with [Accelerator.GPU] and [Precision.FAST], and try them on the phones that you care about. The library
 * does not choose the GPU by itself.
 *
 * @property voices The voices of the model, known without its files. In the order of [BokbokTts.voices], so the first
 * is the default.
 */
// The genders and accents are only what the authors state. For nano, pico and mini, these are the tables "Voices" of
// the model cards, huggingface.co/KittenML/kitten-tts-2-nano, -pico and -mini, which say nothing about accents. For
// Kokoro, it is huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md.
public enum class BokbokModel(public val voices: List<BokbokVoice>) {
    /** 95 MB to download, ten voices. A good first choice: it sounds better than pico. */
    NANO(
        female("eleanor", "martha", "serena", "iris", "grace", "edith") + male("otis", "vincent", "max", "danny")
    ),

    /** 55 MB to download, four voices. The smallest, and about twice as fast as nano. */
    PICO(female("eleanor", "edith") + male("otis", "frank")),

    /**
     * 355 MB to download, 11 voices. The large model of the same family.
     *
     * Use the GPU for it on a phone. On a Snapdragon 8 Elite, the CPU was only two to three times as fast as real time,
     * and slower once the phone was warm.
     */
    MINI(
        female("eleanor", "martha", "serena", "iris", "grace", "edith", "diana")
            + male("otis", "vincent", "max", "danny")
    ),

    /**
     * 364 MB to download, 28 voices. Kokoro, by hexgrad. Its eight British voices, `bf_…` and `bm_…`, read American
     * pronunciations.
     *
     * Use the GPU for it on a phone. On a Snapdragon 8 Elite, the CPU was only two to three times as fast as real time.
     * In a warm phone it could barely keep up, so the speech can break off.
     */
    KOKORO(
        female(
            "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river",
            "af_sarah", "af_sky", accent = Accent.AMERICAN,
        ) + male(
            "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa",
            accent = Accent.AMERICAN,
        ) + female("bf_alice", "bf_emma", "bf_isabella", "bf_lily", accent = Accent.BRITISH)
            + male("bm_daniel", "bm_fable", "bm_george", "bm_lewis", accent = Accent.BRITISH)
    );

    /** What the names of its files begin with. */
    internal val fileName get() = name.lowercase()
}

/**
 * Where the files of a model are.
 *
 * @property path The folder and the name of the model: for `/some/folder/nano`, the files are `nano.ktw`, `nano_en.ktv`
 * and `en_frontend.ktf` in `/some/folder`. They must not change while an engine uses them.
 * If they come from a download or from the app's assets, do not store the path: it changes with updates of the app.
 */
public class BokbokModelFiles(public val path: File) {
    internal val files = ModelFiles(path, listOf("${path.name}.ktw", "${path.name}_en.ktv", "en_frontend.ktf"))
}

/** The files [names] of a model, next to [path]. */
internal class ModelFiles(val path: File, val names: List<String>) {
    /** Throws [BokbokException.ModelMissing] for the first file that is not there. */
    internal fun check() {
        names.firstOrNull { !path.resolveSibling(it).exists() }?.let { throw BokbokException.ModelMissing(it) }
    }

    /**
     * What it means when the library cannot open the model, or cannot speak with it. [kind] is its `BB_ERROR_*`: only a
     * damaged file is worth another download.
     */
    internal fun modelError(message: String, kind: Int): BokbokException {
        // From the file's name on: the whole path would fill the screen of a phone.
        val start = names.map { message.lastIndexOf("$it: ") }.firstOrNull { it >= 0 } ?: 0
        val reason = message.substring(start)
        return when (kind) {
            ERROR_DAMAGED_FILE -> BokbokException.ModelDamaged(reason)
            ERROR_ACCELERATOR -> BokbokException.AcceleratorFailed(reason)
            else -> BokbokException.Engine(reason)
        }
    }
}

/**
 * The model that the app contains, as the assets in [folder]: for nano, these are `nano.ktw`, `nano_en.ktv` and
 * `en_frontend.ktf`.
 *
 * The engine cannot open assets, so the first call after each installation or update of the app copies the files. The
 * model then takes up its space twice. Later calls return at once.
 *
 * The first call of a new version of the app also deletes the copies of the old one. If a later version gets its model
 * in another way, for example as a download, and calls this no more, it has to delete them itself. They are in the
 * folders whose names begin with `assets-`; other folders there are downloads:
 * ```
 * File(context.noBackupFilesDir, "bokbok")
 *     .listFiles { file -> file.name.startsWith("assets-") }
 *     ?.forEach { it.deleteRecursively() }
 * ```
 *
 * @throws BokbokException.ModelMissing With the name of the first file that is not there.
 * @throws BokbokException.Storage If a file cannot be copied, for example because there is not enough free space.
 */
public suspend fun BokbokModel.fromAssets(context: Context, folder: String = "bokbok"): BokbokModelFiles =
    try {
        BokbokModelFiles(copyAssets(context, folder, fileName) { BokbokModelFiles(it).files })
    } catch (e: IOException) {
        throw BokbokException.Storage(e.toString(), e)
    }

/** Copies the files that [filesOf] names for a path, and returns the path. Its last part is [fileName]. */
internal suspend fun copyAssets(
    context: Context, folder: String, fileName: String, filesOf: (File) -> ModelFiles,
): File =
    withContext(Dispatchers.IO) {
        val root = File(context.noBackupFilesDir, "bokbok")
        val version = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        val ofThisVersion = File(root, "assets-$version")
        // A hash, because the folder can have any characters and any length.
        val copies = File(ofThisVersion, UUID.nameUUIDFromBytes(folder.toByteArray()).toString())
        val files = filesOf(File(copies, fileName))
        Files.createDirectories(root.toPath())
        copying.withLock {
            RandomAccessFile(File(root, "assets.lock"), "rw").use { lock ->
                // Closing the file unlocks it, and so does the end of the process.
                while (lock.channel.tryLock() == null) delay(20.milliseconds)
                // First, to make room. The app has no use for them any more.
                root.listFiles { file -> file.name.startsWith("assets-") && file != ofThisVersion }
                    ?.forEach { it.deleteRecursively() }
                Files.createDirectories(copies.toPath())
                for (name in files.names) {
                    val copy = File(copies, name)
                    if (!copy.exists()) copyAsset(context, "$folder/$name", copy)
                }
            }
        }
        files.path
    }

/** Two calls at once would write to the same file. The lock on a file is for other processes of the app only. */
private val copying = Mutex()

/** The copy gets its name only when it is complete. */
private suspend fun copyAsset(context: Context, asset: String, copy: File) {
    val input = try {
        context.assets.open(asset)
    } catch (_: FileNotFoundException) {
        throw BokbokException.ModelMissing(copy.name)
    }
    val partial = File("$copy.part")
    try {
        input.use {
            partial.outputStream().use { output ->
                val block = ByteArray(1 shl 16)
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val count = input.read(block)
                    if (count < 0) break
                    output.write(block, 0, count)
                }
                // Otherwise the new name could survive a power failure, and the contents not.
                output.fd.sync()
            }
        }
        Files.move(partial.toPath(), copy.toPath(), ATOMIC_MOVE)
    } finally {
        partial.delete() // it is not there any more if all went well
    }
}
