package io.github.whyisitworking.kittenoxide.download

import io.github.whyisitworking.kittenoxide.KittenException
import io.github.whyisitworking.kittenoxide.KittenModel
import io.github.whyisitworking.kittenoxide.KittenModelFiles
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.job
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.security.MessageDigest
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds

/**
 * A file of a model, as this version of the package needs it.
 *
 * @property sha256 In hexadecimal.
 */
internal data class ModelFile(val name: String, val size: Long, val sha256: String)

/**
 * The downloaded models: `<root>/<revision>/<name>`, and `<name>.part` until a file is complete and checked.
 *
 * The unit of work is a transfer, which brings one file. Every `download` waits for one transfer after another, and
 * calls that need the same file wait for the same one. A transfer that nobody waits for is abandoned.
 *
 * @param timeout How long the server may say nothing.
 */
internal class ModelStore(
    private val root: File,
    private val revision: String,
    private val files: Map<KittenModel, List<ModelFile>>,
    private val timeout: Duration = 30.seconds,
    private val openPartial: (File, append: Boolean) -> OutputStream = ::FileOutputStream,
    private val freeSpace: (File) -> Long = File::getUsableSpace,
) {
    /** One call of [download]. */
    private class Call(val model: KittenModel, val job: Job)

    private inner class Transfer(file: ModelFile, source: String) {
        val job = scope.async(start = CoroutineStart.LAZY) { run(this@Transfer, file, source) }
        val received = MutableStateFlow(partialSize(file))

        // Under the lock.

        val waiting = mutableSetOf<Call>()

        /** Nobody can join any more, and it must not touch files. */
        var isAbandoned = false
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    /**
     * Files are made, renamed and deleted only under this lock, and it guards what follows. Jobs are never cancelled
     * under it, because that runs code of others at once.
     */
    private val lock = Any()
    private val calls = mutableSetOf<Call>()

    /** By the name of the file. */
    private val transfers = mutableMapOf<String, Transfer>()

    /** Held by [deleteDownload], so that a file stays the same while it is checked. */
    private val deleting = Mutex()

    /** Held while a `.part` is open for writing. An abandoned transfer may need a moment to close it. */
    private val writing = files.values.flatten().associate { it.name to Mutex() }

    // What is there

    fun downloadSize(model: KittenModel): Long = files.getValue(model).sumOf { it.size }

    fun isDownloaded(model: KittenModel): Boolean = files.getValue(model).all(::isPresent)

    /** By name and size. The checksum was compared before the file got its name. */
    private fun isPresent(file: ModelFile) = final(file).length() == file.size

    private val folder = File(root, revision)
    private fun final(file: ModelFile) = File(folder, file.name)
    private fun partial(file: ModelFile) = File(folder, "${file.name}.part")

    /** What counts as received: a `.part` that is too long is of no use. */
    private fun partialSize(file: ModelFile) = partial(file).length().let { if (it > file.size) 0 else it }

    // Downloading

    suspend fun download(
        model: KittenModel, source: String, onProgress: (DownloadProgress) -> Unit = {},
    ): KittenModelFiles = withContext(Dispatchers.IO) {
        // The job is that of this block only, so that `deleteDownload` can cancel it.
        val call = Call(model, currentCoroutineContext().job)
        synchronized(lock) { calls += call }
        try {
            val meter = Meter(downloadSize(model), onProgress)
            do {
                bring(call, source, meter)
                // Not if another call of `deleteDownload` has just found that a shared file is damaged.
                val isComplete = synchronized(lock) {
                    call.job.ensureActive()
                    isDownloaded(model).also { if (it) complete(call) }
                }
            } while (!isComplete)
            KittenModelFiles(File(folder, model.name.lowercase()))
        } catch (e: IOException) {
            call.job.ensureActive()
            throw KittenException.Download(e.message ?: e.toString(), e)
        } finally {
            synchronized(lock) { calls -= call }
        }
    }

    /** Under the lock. From here on, [deleteDownload] finds a complete model and no call. */
    private fun complete(call: Call) {
        calls -= call
        try {
            // The shared files are at this revision now, also for the other models.
            removeOldRevisions(call.model, keepsShared = false)
        } catch (_: IOException) {
            // It costs space only, and the next call tries again.
        }
    }

    private suspend fun bring(call: Call, source: String, meter: Meter) {
        val all = files.getValue(call.model)
        if (!isDownloaded(call.model)) {
            Files.createDirectories(folder.toPath())
            all.filterNot(::isPresent).forEach { reuse(it) }
        }
        meter.set(all.associate { it.name to if (isPresent(it)) it.size else partialSize(it) })
        val missing = all.filterNot(::isPresent)
        if (missing.isEmpty()) return
        if (!source.startsWith("https://", ignoreCase = true) && !source.startsWith("http://", ignoreCase = true)) {
            throw KittenException.Download("The address $source is not one of http or https.")
        }
        checkSpace(missing)
        for (file in missing) {
            fetch(file, source, call, meter)
            meter.set(mapOf(file.name to file.size))
        }
    }

    private fun checkSpace(missing: List<ModelFile>) {
        val needed = missing.sumOf { it.size - partialSize(it) }
        val free = freeSpace(folder)
        if (free >= needed) return
        val megabyte = 1_000_000
        throw KittenException.Download(
            "There is not enough free space: it needs ${needed / megabyte + 1} MB, and there is ${free / megabyte} MB.")
    }

    /** Waits until the file is there. Joins the transfer that is under way, or begins one. */
    private suspend fun fetch(file: ModelFile, source: String, call: Call, meter: Meter) {
        val transfer = synchronized(lock) {
            call.job.ensureActive()
            // Another call may have brought it since this one looked.
            if (isPresent(file)) return
            val transfer = transfers[file.name]?.takeUnless { it.isAbandoned }
                ?: Transfer(file, source).also { transfers[file.name] = it }
            transfer.apply { waiting += call }
        }
        try {
            coroutineScope {
                // Here and not in the transfer, which must not depend on what the app does.
                val reports = launch { transfer.received.collect { meter.set(mapOf(file.name to it)) } }
                transfer.job.await()
                reports.cancel()
            }
        } finally {
            val isLast = synchronized(lock) {
                transfer.waiting -= call
                transfer.waiting.isEmpty().also { if (it) transfer.isAbandoned = true }
            }
            if (isLast) transfer.job.cancel() // does nothing if it has ended
        }
    }

    /** How many calls wait for the file. For tests. */
    fun callers(name: String): Int = synchronized(lock) { transfers[name]?.waiting?.size ?: 0 }

    // A transfer

    private suspend fun run(transfer: Transfer, file: ModelFile, source: String) {
        try {
            while (true) {
                // Waits until an abandoned transfer has closed the file.
                val offset = writing.getValue(file.name).withLock { partialSize(file) }
                transfer.received.value = offset
                if (offset == file.size || request(transfer, file, source, offset)) break
            }
            install(transfer, file)
        } finally {
            synchronized(lock) { if (transfers[file.name] === transfer) transfers -= file.name }
        }
    }

    /**
     * Completes the `.part`, which has [offset] bytes. Returns false if it has to start again, which happens once at
     * most: the next request has no range.
     */
    private suspend fun request(transfer: Transfer, file: ModelFile, source: String, offset: Long) = coroutineScope {
        val connection = URL("${source.trimEnd('/')}/${file.name}").openConnection() as HttpURLConnection
        // Ends a read that is waiting. On another thread, since the one of this function is blocked by it.
        val watch = launch(start = CoroutineStart.UNDISPATCHED) {
            try {
                awaitCancellation()
            } finally {
                connection.disconnect()
            }
        }
        try {
            connection.connectTimeout = timeout.inWholeMilliseconds.toInt()
            connection.readTimeout = timeout.inWholeMilliseconds.toInt()
            connection.useCaches = false
            // Sizes and ranges are those of the plain file. Android would ask for gzip.
            connection.setRequestProperty("Accept-Encoding", "identity")
            // The system would keep the connection for a while. After a change of the network it may be dead.
            connection.setRequestProperty("Connection", "close")
            if (offset > 0) connection.setRequestProperty("Range", "bytes=$offset-")
            try {
                connection.connect()
            } catch (e: IllegalArgumentException) { // as for a port that is too large
                throw IOException("The address $source cannot be used: ${e.message}", e)
            }
            ensureActive() // before the connection was there, `watch` could not end it
            val start = check(connection, file, offset)
            if (start != null) {
                receive(connection, transfer, file, start)
            } else {
                whileWanted(transfer) { delete(partial(file)) }
            }
            start != null
        } finally {
            watch.cancel()
            connection.disconnect()
        }
    }

    /**
     * Checks all that can be checked before there is a file. Returns where the answer begins, or null if the server has
     * nothing after [offset].
     */
    private fun check(connection: HttpURLConnection, file: ModelFile, offset: Long): Long? {
        val status = connection.responseCode
        val start = when {
            status == 200 -> 0
            status == 206 && offset > 0 -> offset
            status == 416 && offset > 0 -> return null
            else -> throw KittenException.Download("The server answered with status $status for ${file.name}.")
        }
        val range = connection.getHeaderField("Content-Range")
        if (status == 206 && range?.startsWith("bytes $offset-") != true) {
            throw KittenException.Download("The server sent the wrong part of ${file.name}: $range.")
        }
        if (connection.contentType?.startsWith("text/html", ignoreCase = true) == true) {
            throw KittenException.Download(
                "The server sent a web page instead of ${file.name}. Perhaps the network asks for a login.")
        }
        val length = connection.contentLengthLong
        if (length >= 0 && length != file.size - start) throw wrongLength(file)
        return start
    }

    /** Writes the answer to the `.part`, from [start] on. */
    private suspend fun receive(connection: HttpURLConnection, transfer: Transfer, file: ModelFile, start: Long) {
        writing.getValue(file.name).withLock {
            var received = start
            val input = connection.inputStream
            whileWanted(transfer) { openPartial(partial(file), start > 0) }.use { output ->
                transfer.received.value = start
                val block = ByteArray(1 shl 16)
                while (received <= file.size) {
                    currentCoroutineContext().ensureActive()
                    val count = input.read(block)
                    if (count < 0) break
                    received += count
                    if (received > file.size) break
                    // Before writing, so that nobody finds more on the disk than has been reported.
                    transfer.received.value = received
                    output.write(block, 0, count)
                }
            }
            if (received == file.size) return
            // Some systems say nothing when a connection breaks. What has come until then is good.
            if (received < file.size && connection.contentLengthLong >= 0) throw IOException("The connection was lost.")
            whileWanted(transfer) { delete(partial(file)) }
            throw wrongLength(file)
        }
    }

    private fun wrongLength(file: ModelFile) =
        KittenException.Download("The server sent something else than ${file.name}: its length differs.")

    /**
     * Checks the whole `.part` and gives it its final name. An engine may have an older file of that name open: it
     * keeps that one, since renaming replaces the file and does not write to it.
     */
    private suspend fun install(transfer: Transfer, file: ModelFile) {
        val isRight = sha256(partial(file)) == file.sha256
        whileWanted(transfer) {
            if (isRight) move(partial(file), final(file)) else delete(partial(file))
        }
        if (!isRight) {
            throw KittenException.Download("${file.name} is not the expected file: its checksum differs.")
        }
    }

    /** For what changes files. An abandoned transfer must not disturb the next one, or bring back what is deleted. */
    private inline fun <T> whileWanted(transfer: Transfer, act: () -> T): T = synchronized(lock) {
        if (transfer.isAbandoned) throw CancellationException("Nobody waits for the file.")
        act()
    }

    private suspend fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            // Otherwise the new name could survive a power failure, and the contents not.
            input.fd.sync()
            val block = ByteArray(1 shl 16)
            while (true) {
                currentCoroutineContext().ensureActive()
                val count = input.read(block)
                if (count < 0) break
                digest.update(block, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun move(from: File, to: File) {
        Files.move(from.toPath(), to.toPath(), ATOMIC_MOVE)
    }

    private fun delete(file: File) {
        Files.deleteIfExists(file.toPath())
    }

    // Deleting

    /** Ends the downloads of the model with [CancellationException]. */
    suspend fun deleteDownload(model: KittenModel): Unit = withContext(Dispatchers.IO) {
        deleting.withLock {
            // Before the model's own files: if the app ends in between, the model is still there to be deleted again.
            deleteDamaged(files.getValue(model).filter { it.name !in ownNames(model) })
            while (true) {
                synchronized(lock) { calls.filter { it.model == model } }.forEach { it.job.cancel() }
                val isDone = synchronized(lock) {
                    // Otherwise a new call has come in between.
                    calls.none { it.model == model && it.job.isActive }.also { if (it) deleteFiles(model) }
                }
                if (isDone) break
            }
        }
    }

    /**
     * Of the [shared] files, which may stay for other models. The app may delete this model because one of them is
     * damaged, and [isPresent] would never notice. The others then need a download too.
     */
    private suspend fun deleteDamaged(shared: List<ModelFile>) = try {
        for (file in shared.filter(::isPresent)) {
            // Not under the lock, since it takes a while. Nobody else deletes or replaces a file that is present.
            val hash = try { sha256(final(file)) } catch (_: IOException) { null } // unreadable is damaged, too
            if (hash != file.sha256) synchronized(lock) { delete(final(file)) }
        }
    } catch (e: IOException) {
        throw KittenException.Storage(e.toString(), e)
    }

    private fun deleteFiles(model: KittenModel) = try {
        val othersNeedShared = calls.any { it.model != model && it.job.isActive } ||
            others(model).keys.any { other -> (oldFolders() + folder).any { hasOwn(it, other) } }
        val names = if (othersNeedShared) ownNames(model) else files.getValue(model).map { it.name }
        for (name in names) {
            // Only cancelled calls still wait for it. The last one to leave ends it.
            transfers[name]?.isAbandoned = true
            delete(folder, name)
        }
        removeOldRevisions(model, othersNeedShared)
    } catch (e: IOException) {
        throw KittenException.Storage(e.toString(), e)
    }

    private fun others(model: KittenModel) = files.filterKeys { it != model }

    /** The names of the files that no other model uses. */
    private fun ownNames(model: KittenModel) =
        files.getValue(model).map { it.name } - others(model).values.flatten().map { it.name }.toSet()

    /** Whether something of the model is there, apart from what others use too. */
    private fun hasOwn(folder: File, model: KittenModel) =
        ownNames(model).any { File(folder, it).exists() || File(folder, "$it.part").exists() }

    private fun delete(folder: File, name: String) {
        delete(File(folder, "$name.part"))
        delete(File(folder, name))
    }

    // Other revisions, from before an update of the app

    /** Without the copies that `fromAssets` makes next to them. */
    private fun oldFolders() =
        root.listFiles().orEmpty().filter { it.isDirectory && it.name != revision && !it.name.startsWith("assets-") }

    /**
     * Takes the file from another revision if it is the same one. Moves it, because Android does not allow hard links:
     * another model that still has its files there finds it here when it is updated.
     */
    private suspend fun reuse(file: ModelFile) {
        for (old in oldFolders().map { File(it, file.name) }.filter { it.length() == file.size }) {
            val hash = try { sha256(old) } catch (_: IOException) { continue } // another call has just taken it
            if (hash != file.sha256) continue
            val job = currentCoroutineContext().job
            synchronized(lock) {
                job.ensureActive()
                if (isPresent(file) || !old.exists()) return
                move(old, final(file))
                if (transfers[file.name]?.isAbandoned != false) delete(partial(file))
            }
            return
        }
    }

    /**
     * Keeps the own files of other models. Files are moved between the folders, so a shared one may be in a folder
     * without any of these: [keepsShared] says whether another model still needs it.
     */
    private fun removeOldRevisions(model: KittenModel, keepsShared: Boolean) {
        val shared = files.getValue(model).map { it.name } - ownNames(model).toSet()
        for (folder in oldFolders()) {
            val isUsed = others(model).keys.any { hasOwn(folder, it) } ||
                (keepsShared && shared.any { File(folder, it).exists() })
            if (isUsed) {
                (if (keepsShared) ownNames(model) else ownNames(model) + shared).forEach { delete(folder, it) }
            } else {
                folder.walkBottomUp().forEach(::delete)
            }
        }
    }
}

/** Adds up the progress of one call of `download`. */
private class Meter(private val total: Long, private val onProgress: (DownloadProgress) -> Unit) {
    private val received = mutableMapOf<String, Long>()
    private var last = -1L

    fun set(files: Map<String, Long>) {
        received += files
        val sum = received.values.sum()
        if (sum == last) return
        last = sum
        onProgress(DownloadProgress(sum, total))
    }
}
