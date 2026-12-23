package io.github.whyisitworking.kittenoxide

import android.content.Context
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

/** The models there are. Both speak English. Minor versions may add models, so a `when` needs an `else`. */
public enum class KittenModel {
    /** The better sound. */
    NANO,

    /** The smaller and faster one. */
    PICO,
}

/**
 * Where the files of a model are.
 *
 * @property path The folder and the name of the model: for `/some/folder/nano`, the files are `nano.ktw`, `nano_en.ktv`
 * and `en_frontend.ktf` in `/some/folder`. They must not change while an engine uses them.
 * If they come from a download or from the app's assets, do not store the path: it changes with updates of the app.
 */
public class KittenModelFiles(public val path: File) {
    internal val names = listOf("${path.name}.ktw", "${path.name}_en.ktv", "en_frontend.ktf")

    /** Throws [KittenException.ModelMissing] for the first file that is not there. */
    internal fun check() {
        names.firstOrNull { !path.resolveSibling(it).exists() }?.let { throw KittenException.ModelMissing(it) }
    }

    /**
     * What the library's message about a failed opening means. If it names a file, that is damaged, unless the system
     * refused to open it: such a message ends with the system's number. All else is not about the files.
     */
    internal fun openingError(message: String): KittenException {
        val start = names.map { message.lastIndexOf("$it: ") }.firstOrNull { it >= 0 }
            ?: return KittenException.Engine(message)
        val reason = message.substring(start) // the whole path would fill the screen of a phone
        return if ("(os error " in reason) KittenException.Engine(reason) else KittenException.ModelDamaged(reason)
    }
}

/**
 * The model that the app contains, as the assets in [folder]: for nano, these are `nano.ktw`, `nano_en.ktv` and
 * `en_frontend.ktf`.
 *
 * The engine cannot open assets, so the first call after each installation or update of the app copies the files. The
 * model then takes up its space twice. Later calls return at once.
 *
 * @throws KittenException.ModelMissing With the name of the first file that is not there.
 * @throws KittenException.Storage If a file cannot be copied, for example because there is not enough free space.
 */
public suspend fun KittenModel.fromAssets(context: Context, folder: String = "kitten"): KittenModelFiles =
    try {
        copyAssets(context, folder)
    } catch (e: IOException) {
        throw KittenException.Storage(e.toString(), e)
    }

private suspend fun KittenModel.copyAssets(context: Context, folder: String): KittenModelFiles =
    withContext(Dispatchers.IO) {
        val root = File(context.noBackupFilesDir, "kitten-oxide")
        val version = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        val ofThisVersion = File(root, "assets-$version")
        // A hash, because the folder can have any characters and any length.
        val copies = File(ofThisVersion, UUID.nameUUIDFromBytes(folder.toByteArray()).toString())
        val files = KittenModelFiles(File(copies, name.lowercase()))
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
        files
    }

/** Two calls at once would write to the same file. The lock on a file is for other processes of the app only. */
private val copying = Mutex()

/** The copy gets its name only when it is complete. */
private suspend fun copyAsset(context: Context, asset: String, copy: File) {
    val input = try {
        context.assets.open(asset)
    } catch (_: FileNotFoundException) {
        throw KittenException.ModelMissing(copy.name)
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
