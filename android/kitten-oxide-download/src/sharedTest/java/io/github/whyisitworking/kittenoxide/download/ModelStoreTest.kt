package io.github.whyisitworking.kittenoxide.download

import io.github.whyisitworking.kittenoxide.KittenException
import io.github.whyisitworking.kittenoxide.KittenModel
import io.github.whyisitworking.kittenoxide.KittenModel.KOKORO
import io.github.whyisitworking.kittenoxide.KittenModel.MINI
import io.github.whyisitworking.kittenoxide.KittenModel.NANO
import io.github.whyisitworking.kittenoxide.KittenModel.PICO
import io.github.whyisitworking.kittenoxide.download.TestServer.Response
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.random.Random
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.measureTime

class ModelStoreTest {
    private val shared = Fake("en_frontend.ktf", 200_000)
    private val nano = listOf(Fake("nano.ktw", 400_000), Fake("nano_en.ktv", 30_000))
    private val pico = listOf(Fake("pico.ktw", 300_000), Fake("pico_en.ktv", 20_000))
    private val mini = listOf(Fake("mini.ktw", 500_000), Fake("mini_en.ktv", 25_000))
    private val kokoro = listOf(Fake("kokoro.ktw", 500_000), Fake("kokoro_en.ktv", 40_000))
    private val files = (nano + pico + mini + kokoro + shared).associate { it.name to it.data }

    private val root = Files.createTempDirectory("ModelStoreTest").toFile()
    private val servers = mutableListOf<TestServer>()

    @After fun cleanUp() {
        servers.forEach { it.close() }
        root.deleteRecursively()
    }

    // Downloading

    @Test fun downloadsAndVerifies() = test {
        val (store, server) = store() to serve()
        assertFalse(store.isDownloaded(PICO))
        assertEquals(520_000, store.downloadSize(PICO))
        val log = ProgressLog()
        val model = store.download(PICO, server.url, log::add)
        assertEquals(File(root, "r1/pico"), model.path)
        assertEquals(
            setOf("/models/pico.ktw", "/models/pico_en.ktv", "/models/en_frontend.ktf"),
            server.requests.map { it.path }.toSet(),
        )
        // Otherwise Android asks for gzip by itself, which breaks sizes and ranges.
        assertTrue(server.requests.all { it.headers["accept-encoding"] == "identity" })
        assertWhole(pico + shared)
        assertEquals(listOf("en_frontend.ktf", "pico.ktw", "pico_en.ktv"), names("r1"))
        assertTrue(store.isDownloaded(PICO))
        assertFalse(store.isDownloaded(NANO))
        assertEquals(DownloadProgress(0, 520_000), log.first())
        assertEquals(1f, log.last().fraction)
        assertTrue(log.neverFalls)

        val again = ProgressLog()
        assertEquals(model.path, store.download(PICO, server.url, again::add).path)
        assertEquals(3, server.requests.size)
        assertEquals(listOf(1f), again.map { it.fraction })
    }

    @Test fun resumes() = test {
        val (store, server) = store() to serve()
        val half = 150_000
        server.answer = { good(it).copy(dropsAfter = if (it.name == "pico.ktw") half else null) }
        assertDownloadFails { store.download(PICO, server.url) }
        assertEquals(half, size("r1/pico.ktw.part"))

        server.answer = ::good
        val before = server.requests.size
        val onDisk = names("r1").sumOf { size("r1/$it") }
        val log = ProgressLog()
        store.download(PICO, server.url, log::add)
        assertEquals("bytes=$half-", server.requests.drop(before).first { it.name == "pico.ktw" }.range)
        assertEquals(onDisk.toLong(), log.first().received)
        assertTrue(log.neverFalls)
        assertWhole(pico + shared)
    }

    @Test fun serverIgnoresRange() = test {
        val (store, server) = store() to serve { Response(body = files.getValue(it.name)) }
        write(pico[0].data.copyOf(100_000), "r1/pico.ktw.part")
        store.download(PICO, server.url)
        assertTrue(server.requests.any { it.range == "bytes=100000-" })
        assertWhole(pico + shared)
    }

    @Test fun rangeNotSatisfiable() = test {
        val (store, server) = store() to serve { if (it.range == null) good(it) else Response(416) }
        write(pico[0].data.copyOf(100_000), "r1/pico.ktw.part")
        store.download(PICO, server.url)
        assertEquals(
            listOf("bytes=100000-", null), server.requests.filter { it.name == "pico.ktw" }.map { it.range })
        assertWhole(pico + shared)
    }

    @Test fun alwaysNotSatisfiable() = test {
        val (store, server) = store() to serve { Response(416) }
        write(pico[0].data.copyOf(100_000), "r1/pico.ktw.part")
        assertDownloadFails("416") { store.download(PICO, server.url) }
        assertEquals(2, server.requests.size)
    }

    @Test fun wrongPartOfTheFile() = test {
        val (store, server) = store() to serve {
            val all = files.getValue(it.name)
            val size = all.size - (it.offset ?: 0)
            Response(206, mapOf("Content-Range" to "bytes 0-${size - 1}/${all.size}"), all.copyOf(size))
        }
        write(pico[0].data.copyOf(100_000), "r1/pico.ktw.part")
        assertDownloadFails { store.download(PICO, server.url) }
        assertEquals(100_000, size("r1/pico.ktw.part"))
    }

    @Test fun wrongHash() = test {
        val (store, server) = store() to serve {
            if (it.name == "pico.ktw") Response(body = ByteArray(300_000)) else good(it)
        }
        assertDownloadFails("pico.ktw") { store.download(PICO, server.url) }
        assertFalse(names("r1").any { it.startsWith("pico.ktw") })
        assertFalse(store.isDownloaded(PICO))
    }

    @Test fun loginPage() = test {
        val page = "<html><body>Welcome to our Wi-Fi</body></html>".toByteArray()
        for (tellsLength in listOf(true, false)) {
            val (store, server) = store() to serve {
                Response(headers = mapOf("Content-Type" to "text/html"), body = page, tellsLength = tellsLength)
            }
            write(pico[0].data.copyOf(100_000), "r1/pico.ktw.part")
            assertDownloadFails { store.download(PICO, server.url) }
            assertFalse(store.isDownloaded(PICO))
            // What was there before is still good.
            assertEquals(listOf("pico.ktw.part"), names("r1"))
            assertEquals(100_000, size("r1/pico.ktw.part"))
        }
    }

    /** A page that does not even say that it is one, or how long it is. */
    @Test fun bodyOfAnotherLength() = test {
        for (size in listOf(1000, 5_000_000)) {
            val (store, server) = store() to serve { Response(body = ByteArray(size), tellsLength = false) }
            assertDownloadFails { store.download(PICO, server.url) }
            assertEquals(emptyList<String>(), names("r1"))
        }
    }

    @Test fun httpError() = test {
        for (status in listOf(404, 503)) {
            val (store, server) = store() to serve { Response(status, body = "Sorry".toByteArray()) }
            assertDownloadFails("$status") { store.download(PICO, server.url) }
            assertEquals(emptyList<String>(), names("r1"))
        }
    }

    /** Whatever the app names, it gets an error that it can catch as a `KittenException`. */
    @Test fun addressesThatCannotWork() = test {
        for (source in listOf(
            "ftp://example.com/models", "", "https://", "http:///models", "http://[/models", "http://exa mple/models",
            "http://localhost:99999/models", "https://localhost:-5/models",
        )) {
            val failure = runCatching { store().download(PICO, source) }.exceptionOrNull()
            assertTrue("$source: $failure", failure is KittenException.Download)
        }
    }

    @Test fun noServer() = test {
        val url = serve().apply { close() }.url
        assertDownloadFails { store().download(PICO, url) }
        assertDownloadFails("http") { store().download(PICO, "file://$root") }
    }

    @Test fun silentServer() = test {
        val server = serve { good(it).copy(holdsAfter = 10_000) }
        assertDownloadFails { store(timeout = 2.seconds).download(PICO, server.url) }
        assertEquals(10_000, size("r1/pico.ktw.part"))
    }

    @Test fun killedHalfway() = test {
        val (store, server) = store() to serve()
        write(shared.data, "r1/en_frontend.ktf")
        write(pico[0].data.copyOf(100_000), "r1/pico.ktw.part")
        assertFalse(store.isDownloaded(PICO))
        val log = ProgressLog()
        store.download(PICO, server.url, log::add)
        assertEquals(
            setOf("pico.ktw" to "bytes=100000-", "pico_en.ktv" to null),
            server.requests.map { it.name to it.range }.toSet(),
        )
        assertEquals(2, server.requests.size)
        assertEquals(300_000, log.first().received)
        assertWhole(pico + shared)
    }

    @Test fun partialAlreadyComplete() = test {
        val (store, server) = store() to serve()
        write(shared.data, "r1/en_frontend.ktf")
        write(pico[1].data, "r1/pico_en.ktv")
        write(pico[0].data, "r1/pico.ktw.part")
        store.download(PICO, server.url)
        assertEquals(0, server.requests.size)
        assertWhole(pico + shared)
    }

    @Test fun partialTooLong() = test {
        val (store, server) = store() to serve()
        write(pico[0].data + 0, "r1/pico.ktw.part")
        val log = ProgressLog()
        store.download(PICO, server.url, log::add)
        assertEquals(listOf(null, null, null), server.requests.map { it.range })
        assertEquals(0, log.first().received)
        assertWhole(pico + shared)
    }

    /** As on a full disk. */
    @Test fun writeFailsHalfway() = test {
        val server = serve()
        val full = ModelStore(root, "r1", mapOf(PICO to (pico + shared).map { it.file }), openPartial = ::SmallDisk)
        assertDownloadFails("No space") { full.download(PICO, server.url) }
        // What was written is good.
        assertEquals(250_000, size("r1/pico.ktw.part"))
        store().download(PICO, server.url)
        assertEquals("bytes=250000-", server.requests[1].range)
        assertWhole(pico + shared)
    }

    /** An engine may have the old file open, so it is replaced and not written to. */
    @Test fun replacesAFileOfTheWrongSize() = test {
        val (store, server) = store() to serve()
        write(ByteArray(10), "r1/pico.ktw")
        File(root, "r1/pico.ktw").inputStream().use { open ->
            assertFalse(store.isDownloaded(PICO))
            store.download(PICO, server.url)
            assertArrayEquals(ByteArray(10), open.readBytes())
        }
        assertWhole(pico + shared)
    }

    @Test fun noSpace() = test {
        val server = serve()
        assertDownloadFails("space") { store(freeSpace = 1024).download(PICO, server.url) }
        assertEquals(0, server.requests.size)
        // What is there already needs no more.
        write(shared.data, "r1/en_frontend.ktf")
        write(pico[0].data.copyOf(100_000), "r1/pico.ktw.part")
        store(freeSpace = 220_000).download(PICO, server.url)
    }

    /** To another host, as on Hugging Face. */
    @Test fun followsRedirects() = test {
        val store = store()
        val cdn = serve()
        val server = serve { Response(302, mapOf("Location" to cdn.url("localhost") + it.name)) }
        write(pico[0].data.copyOf(100_000), "r1/pico.ktw.part")
        store.download(PICO, server.url)
        assertEquals("bytes=100000-", cdn.requests.first { it.name == "pico.ktw" }.range)
        assertTrue(cdn.requests.all { it.headers["accept-encoding"] == "identity" })
        assertWhole(pico + shared)
    }

    /** The system would keep them for a while, to use them again. */
    @Test fun leavesNoConnectionOpen() = test {
        val (store, server) = store() to serve { good(it).run { copy(holdsAfter = body.size) } }
        store.download(PICO, server.url)
        until { server.hungUp == 3 }
    }

    // Several calls

    @Test fun cancelKeepsPartial() = test {
        // On Android, disconnecting ends a read that waits. The JDK lets the read finish first.
        val isAndroid = System.getProperty("java.vm.name") == "Dalvik"
        val store = store(timeout = if (isAndroid) 30.seconds else 5.seconds)
        val server = serve { good(it).copy(holdsAfter = 100_000) }
        val log = ProgressLog()
        val call = async { store.download(PICO, server.url, log::add) }
        until { log.lastOrNull()?.received == 100_000L }
        val waited = measureTime {
            call.cancel()
            assertThrows<CancellationException> { call.await() }
        }
        assertTrue("$waited", waited < 4.seconds)

        // At once, while the first may still be closing its file.
        server.answer = ::good
        withTimeout(20.seconds) { store.download(PICO, server.url) }
        assertEquals(4, server.requests.size)
        assertEquals(server.requests[0].name to "bytes=100000-", server.requests[1].run { name to range })
        assertWhole(pico + shared)
        // No connection stays open.
        until { server.hungUp == 1 }
    }

    /** Before there is an answer. */
    @Test fun cancelledWhileTheServerThinks() = test {
        val server = serve { Thread.sleep(10_000); good(it) }
        val store = store()
        val call = async { store.download(PICO, server.url) }
        until { server.requests.size == 1 }
        val waited = measureTime {
            call.cancel()
            assertThrows<CancellationException> { call.await() }
            server.answer = ::good
            store.download(PICO, server.url)
        }
        assertTrue("$waited", waited < 8.seconds)
        assertWhole(pico + shared)
    }

    /** The file is large, and empty on the disk, so that checking it takes long enough to be caught at it. */
    @Test fun cancelledWhileChecking() = test {
        val size = 1 shl 30
        val block = ByteArray(1 shl 20)
        val digest = MessageDigest.getInstance("SHA-256")
        val whole = measureTime { repeat(size / block.size) { digest.update(block) } }
        val file = ModelFile("pico.ktw", size.toLong(), hex(digest.digest()))
        val store = ModelStore(root, "r1", mapOf(PICO to listOf(file)), freeSpace = { Long.MAX_VALUE })
        val server = serve()
        write(ByteArray(0), "r1/pico.ktw.part")
        RandomAccessFile(File(root, "r1/pico.ktw.part"), "rw").use { it.setLength(size.toLong()) }

        val call = async { store.download(PICO, server.url) }
        until { isChecking() }
        val waited = measureTime {
            call.cancel()
            assertThrows<CancellationException> { call.await() }
            until { !isChecking() }
        }
        assertTrue("$waited of $whole: it went on to the end", waited < whole / 2)
        assertEquals(listOf("pico.ktw.part"), names("r1"))

        store.download(PICO, server.url)
        assertEquals(listOf("pico.ktw"), names("r1"))
        assertEquals(0, server.requests.size)
    }

    @Test fun cancelledBeforeItBegins() = test {
        val (store, server) = store() to serve()
        val call = async {
            try {
                delay(Duration.INFINITE)
            } finally {
                store.download(PICO, server.url)
            }
        }
        call.cancel()
        assertThrows<CancellationException> { call.await() }
        assertEquals(0, server.requests.size)
    }

    @Test fun twoCallsOneDownload() = test {
        val (store, server) = store() to serve { good(it).copy(holdsAfter = 10_000) }
        val logs = List(2) { ProgressLog() }
        val calls = logs.map { async { store.download(PICO, server.url, it::add) } }
        until { store.callers("pico.ktw") == 2 && server.held == 1 }
        server.answer = ::good
        server.release()
        calls.forEach { it.await() }
        assertEquals(listOf("en_frontend.ktf", "pico.ktw", "pico_en.ktv"), server.requests.map { it.name }.sorted())
        assertTrue(logs.all { it.neverFalls && it.last().fraction == 1f })
        assertWhole(pico + shared)
    }

    @Test fun oneOfTwoCallersLeaves() = test {
        val (store, server) = store() to serve { good(it).copy(holdsAfter = 10_000) }
        val calls = List(2) { async { store.download(PICO, server.url) } }
        until { store.callers("pico.ktw") == 2 && server.held == 1 }
        calls[0].cancel()
        // Although the server says nothing.
        assertThrows<CancellationException> { calls[0].await() }
        server.answer = ::good
        server.release()
        calls[1].await()
        assertEquals(3, server.requests.size)
        assertWhole(pico + shared)
    }

    /** A fault of one caller is its own. */
    @Test fun progressThrows() = test {
        val (store, server) = store() to serve { good(it).copy(holdsAfter = 10_000) }
        val good = async { store.download(PICO, server.url) }
        until { store.callers("pico.ktw") == 1 && server.held == 1 }
        val bad = async { store.download(PICO, server.url) { throw IllegalStateException("of the app") } }
        assertEquals("of the app", assertThrows<IllegalStateException> { bad.await() }.message)
        server.answer = ::good
        server.release()
        good.await()
        assertEquals(3, server.requests.size)
    }

    @Test fun allModelsOneSharedFile() = test {
        val (store, server) = store() to serve {
            good(it).copy(holdsAfter = if (it.name == "en_frontend.ktf") 10_000 else null)
        }
        val calls = KittenModel.entries.map { async { store.download(it, server.url) } }
        until { store.callers("en_frontend.ktf") == 4 && server.held == 1 }
        server.release()
        calls.forEach { it.await() }
        assertEquals(1, server.requests.count { it.name == "en_frontend.ktf" })
        assertWhole(nano + pico + mini + kokoro + shared)
    }

    /**
     * Many callers of all models come and go while the models are deleted: nobody waits for ever, and what is there is
     * whole.
     */
    @Test fun callersComeAndGo() = test {
        val (store, server) = store() to serve()
        val random = Random(1)
        repeat(150) {
            val pauses = List(6) { random.nextInt(13).milliseconds }
            val deleted = KittenModel.entries.random(random)
            supervisorScope {
                val calls = List(8) { caller ->
                    async {
                        val call = async { store.download(KittenModel.entries[caller % 4], server.url) }
                        if (caller < 5) {
                            delay(pauses[caller])
                            call.cancel()
                        }
                        try {
                            call.await()
                        } catch (_: CancellationException) {
                        }
                    }
                }
                launch {
                    delay(pauses.last())
                    store.deleteDownload(deleted)
                }
                calls.forEach { it.await() }
            }
            assertWhole((nano + pico + mini + kokoro + shared).filter { it.name in names("r1") })
            KittenModel.entries.forEach { store.deleteDownload(it) }
            assertEquals(emptyList<String>(), names("r1"))
        }
        KittenModel.entries.forEach { store.download(it, server.url) }
        assertWhole(nano + pico + mini + kokoro + shared)
    }

    // Several models, several revisions

    @Test fun sharedFile() = test {
        val (store, server) = store() to serve()
        store.download(NANO, server.url)
        store.download(PICO, server.url)
        assertEquals(1, server.requests.count { it.name == "en_frontend.ktf" })
        store.deleteDownload(NANO)
        assertFalse(store.isDownloaded(NANO))
        assertTrue(store.isDownloaded(PICO))
        assertEquals(listOf("en_frontend.ktf", "pico.ktw", "pico_en.ktv"), names("r1"))
        store.deleteDownload(PICO)
        assertEquals(emptyList<String>(), names("r1"))
        store.deleteDownload(PICO)
    }

    /** It stays until the last of the models that need it is gone, whichever that is. */
    @Test fun sharedFileOfFourModels() = test {
        val own = mapOf(NANO to nano, PICO to pico, MINI to mini, KOKORO to kokoro)
        for (last in KittenModel.entries) {
            val (store, server) = store() to serve()
            KittenModel.entries.forEach { store.download(it, server.url) }
            assertEquals(9, server.requests.size)
            val left = KittenModel.entries.toMutableList()
            for (model in KittenModel.entries - last) {
                store.deleteDownload(model)
                left -= model
                assertFalse(store.isDownloaded(model))
                assertEquals((left.flatMap { own.getValue(it) } + shared).map { it.name }.sorted(), names("r1"))
                assertTrue(left.all(store::isDownloaded))
            }
            store.deleteDownload(last)
            assertEquals(emptyList<String>(), names("r1"))
        }
    }

    /** Nothing but the checksum tells: the size is right. Deleting either model repairs both. */
    @Test fun deleteTakesADamagedSharedFile() = test {
        val (store, server) = store() to serve()
        store.download(NANO, server.url)
        store.download(PICO, server.url)
        write(ByteArray(shared.data.size), "r1/en_frontend.ktf")
        assertTrue(store.isDownloaded(PICO))
        File(root, "r1/en_frontend.ktf").inputStream().use { open ->
            store.deleteDownload(NANO)
            assertEquals(listOf("pico.ktw", "pico_en.ktv"), names("r1"))
            assertFalse(store.isDownloaded(PICO))
            assertArrayEquals(ByteArray(shared.data.size), open.readBytes()) // as an engine that is open
        }
        val before = server.requests.size
        store.download(PICO, server.url)
        assertEquals(listOf("en_frontend.ktf"), server.requests.drop(before).map { it.name })
        assertWhole(pico + shared)
        // From now on it is whole, and stays.
        store.download(NANO, server.url)
        store.deleteDownload(NANO)
        assertWhole(pico + shared)
    }

    /** The app can end at any moment. Once the model has gone, nobody would ask to delete the damaged file. */
    @Test fun damagedSharedFileGoesFirst() = test {
        val (store, server) = store() to serve()
        listOf(NANO, PICO).forEach { store.download(it, server.url) }
        write(ByteArray(shared.data.size), "r1/en_frontend.ktf")
        File(root, "r1/nano.ktw").delete()
        write(ByteArray(1), "r1/nano.ktw/file") // cannot be deleted like a file
        assertThrows<KittenException.Storage> { store.deleteDownload(NANO) }
        assertEquals(listOf("nano.ktw", "nano_en.ktv", "pico.ktw", "pico_en.ktv"), names("r1"))
    }

    /** The app can then try again, since the model is still there. */
    @Test fun damagedSharedFileCannotBeDeleted() = test {
        val (store, server) = store() to serve()
        listOf(NANO, PICO).forEach { store.download(it, server.url) }
        write(ByteArray(shared.data.size), "r1/en_frontend.ktf")
        val folder = File(root, "r1")
        assertTrue(folder.setWritable(false))
        try {
            val error = assertThrows<KittenException.Storage> { store.deleteDownload(NANO) }
            assertTrue(error.message!!, "en_frontend.ktf" in error.message!!)
        } finally {
            folder.setWritable(true)
        }
        assertWhole(nano + pico)
        store.deleteDownload(NANO)
        assertEquals(listOf("pico.ktw", "pico_en.ktv"), names("r1"))
    }

    /** The storage may be faulty there. A new file gets another place. */
    @Test fun sharedFileCannotBeRead() = test {
        val (store, server) = store() to serve()
        listOf(NANO, PICO).forEach { store.download(it, server.url) }
        assertTrue(File(root, "r1/en_frontend.ktf").setReadable(false))
        store.deleteDownload(NANO)
        assertEquals(listOf("pico.ktw", "pico_en.ktv"), names("r1"))
        store.download(PICO, server.url)
        assertWhole(pico)
    }

    /** Pico has found the file before, by its size, and is busy with another one. */
    @Test fun damagedSharedFileGoesDuringADownload() = test {
        val (store, server) = store() to serve()
        store.download(NANO, server.url)
        write(ByteArray(shared.data.size), "r1/en_frontend.ktf")
        server.answer = { good(it).copy(holdsAfter = 10_000) }
        val call = async { store.download(PICO, server.url) }
        until { server.held == 1 }
        store.deleteDownload(NANO)
        server.answer = ::good
        server.release()
        call.await()
        assertTrue(store.isDownloaded(PICO))
        assertWhole(pico + shared)
    }

    /** Only one of the other three needs it, and has not got further than its first bytes. */
    @Test fun sharedFileStaysForAnyOtherDownload() = test {
        for (other in KittenModel.entries - MINI) {
            val (store, server) = store() to serve()
            store.download(MINI, server.url)
            server.answer = { good(it).copy(holdsAfter = 10_000) }
            val call = async { store.download(other, server.url) }
            until { server.held == 1 }
            store.deleteDownload(MINI)
            assertTrue("en_frontend.ktf" in names("r1"))
            server.answer = ::good
            server.release()
            call.await()
            assertEquals(1, server.requests.count { it.name == "en_frontend.ktf" })
            assertTrue(store.isDownloaded(other))
            store.deleteDownload(other)
            assertEquals(emptyList<String>(), names("r1"))
        }
    }

    @Test fun deleteEndsTheDownload() = test {
        val (store, server) = store() to serve { good(it).copy(holdsAfter = 10_000) }
        val log = ProgressLog()
        val call = async { store.download(PICO, server.url, log::add) }
        until { log.lastOrNull()?.received == 10_000L }
        store.deleteDownload(PICO)
        assertEquals(emptyList<String>(), names("r1"))
        assertThrows<CancellationException> { call.await() }
        server.release()
        delay(50.milliseconds)
        assertEquals(emptyList<String>(), names("r1"))
    }

    /** The other model needs the shared file, although it is not complete yet. */
    @Test fun deleteWhileTheOtherModelDownloads() = test {
        val (store, server) = store() to serve()
        store.download(NANO, server.url)
        server.answer = { good(it).copy(holdsAfter = 10_000) }
        val call = async { store.download(PICO, server.url) }
        until { server.held == 1 }
        store.deleteDownload(NANO)
        server.answer = ::good
        server.release()
        call.await()
        assertEquals(1, server.requests.count { it.name == "en_frontend.ktf" })
        assertWhole(pico + shared)
    }

    @Test fun newRevision() = test {
        val (old, server) = store() to serve()
        old.download(NANO, server.url)
        old.download(PICO, server.url)

        // The same size, so that only the hash tells.
        val changed = Fake("nano.ktw", 400_000, seed = 1)
        val new = store("r2", mapOf(NANO to listOf(changed, nano[1], shared), PICO to pico + shared))
        server.answer = { if (it.name == "nano.ktw") Response.file(changed.data, it) else Response(500) }
        assertFalse(new.isDownloaded(NANO))
        val before = server.requests.size
        val log = ProgressLog()
        new.download(NANO, server.url, log::add)
        assertEquals(listOf("nano.ktw"), server.requests.drop(before).map { it.name })
        assertEquals(230_000, log.first().received)
        assertWhole(listOf(changed, nano[1], shared), "r2")
        // Pico's own are still there. The shared one has moved.
        assertEquals(listOf("pico.ktw", "pico_en.ktv"), names("r1"))

        // Nothing of pico has changed.
        new.download(PICO, server.url)
        assertEquals(before + 1, server.requests.size)
        assertWhole(pico, "r2")
        assertEquals(listOf("r2"), names(""))
    }

    /** The new revision only adds models, as the one with mini and Kokoro does. */
    @Test fun newRevisionWithTheSameFiles() = test {
        val server = serve()
        val old = store(files = mapOf(NANO to nano + shared, PICO to pico + shared))
        old.download(NANO, server.url)
        old.download(PICO, server.url)
        assertEquals(5, server.requests.size)

        val new = store("r2")
        for (model in listOf(PICO, NANO)) {
            assertFalse(new.isDownloaded(model))
            val log = ProgressLog()
            new.download(model, server.url, log::add)
            assertEquals(listOf(1f), log.map { it.fraction })
            assertTrue(new.isDownloaded(model))
        }
        assertEquals(5, server.requests.size)
        assertEquals(listOf("r2"), names(""))
        new.download(KOKORO, server.url)
        assertEquals(listOf("kokoro.ktw", "kokoro_en.ktv"), server.requests.drop(5).map { it.name }.sorted())
        assertWhole(nano + pico + kokoro + shared, "r2")
    }

    /** Pico has not been updated yet, and will need the shared file, which nano has moved. */
    @Test fun deleteKeepsWhatAnOldModelNeeds() = test {
        val server = serve()
        listOf(NANO, PICO).forEach { store().download(it, server.url) }
        val new = store("r2")
        new.download(NANO, server.url)
        new.deleteDownload(NANO)
        new.download(PICO, server.url)
        assertEquals(5, server.requests.size)
        assertWhole(pico + shared, "r2")
        assertEquals(listOf("r2"), names(""))
    }

    /** Nano was updated to the second revision and took the shared file along. Pico has stayed at the first. */
    @Test fun deleteKeepsTheSharedFileOfAThirdRevision() = test {
        val server = serve()
        listOf(NANO, PICO).forEach { store().download(it, server.url) }
        store("r2").download(NANO, server.url)
        val new = store("r3")
        new.deleteDownload(NANO)
        assertEquals(listOf("en_frontend.ktf"), names("r2"))
        new.download(PICO, server.url)
        assertEquals(5, server.requests.size)
        assertWhole(pico + shared, "r3")
        assertEquals(listOf("r3"), names(""))
    }

    /** Pico's own files have been moved, and the shared one not yet. */
    @Test fun killedBetweenTwoMoves() = test {
        val (store, server) = store("r2") to serve()
        (nano + shared).forEach { write(it.data, "r1/${it.name}") }
        pico.forEach { write(it.data, "r2/${it.name}") }
        store.deleteDownload(NANO)
        assertEquals(listOf("en_frontend.ktf"), names("r1"))
        store.download(PICO, server.url)
        assertEquals(0, server.requests.size)
        assertWhole(pico + shared, "r2")
        assertEquals(listOf("r2"), names(""))
    }

    /** Nothing downloads pico at the moment, but it has been begun. */
    @Test fun deleteWhileTheOtherModelIsHalfThere() = test {
        val (store, server) = store() to serve()
        store.download(NANO, server.url)
        write(pico[0].data.copyOf(100_000), "r1/pico.ktw.part")
        store.deleteDownload(NANO)
        assertEquals(listOf("en_frontend.ktf", "pico.ktw.part"), names("r1"))
        store.deleteDownload(PICO)
        assertEquals(emptyList<String>(), names("r1"))
    }

    /** With all models at the new revision, nobody needs an old shared file, although it is another one. */
    @Test fun oldSharedFilesDoNotStay() = test {
        val server = serve()
        listOf(NANO, PICO).forEach { store().download(it, server.url) }
        val changed = Fake("en_frontend.ktf", 200_000, seed = 1)
        val new = store("r2", mapOf(NANO to nano + changed, PICO to pico + changed))
        server.answer = { Response.file(changed.data, it) }
        listOf(NANO, PICO).forEach { new.download(it, server.url) }
        assertEquals(6, server.requests.size)
        assertEquals(listOf("r2"), names(""))
    }

    @Test fun deleteTakesOldRevisionsToo() = test {
        store().download(PICO, serve().url)
        store("r2").deleteDownload(PICO)
        assertEquals(emptyList<String>(), names(""))
    }

    /** They are in the same folder, but belong to `fromAssets`. */
    @Test fun leavesCopiedAssetsAlone() = test {
        write(pico[0].data, "assets-1/pico.ktw")
        val (store, server) = store() to serve()
        store.download(PICO, server.url)
        assertEquals(3, server.requests.size)
        store.deleteDownload(PICO)
        assertEquals(listOf("pico.ktw"), names("assets-1"))
    }

    @Test fun deletingFails() = test {
        write(ByteArray(1), "r1/pico.ktw/file") // a folder that is not empty cannot be deleted like a file
        val error = assertThrows<KittenException.Storage> { store().deleteDownload(PICO) }
        assertTrue(error.message!!, "pico.ktw" in error.message!!)
    }

    // Helpers

    /** What a good server says. */
    private fun good(request: TestServer.Request) =
        files[request.name]?.let { Response.file(it, request) } ?: Response(404)

    private fun serve(answer: (TestServer.Request) -> Response = ::good) = TestServer(answer).also { servers += it }

    private fun store(
        revision: String = "r1",
        files: Map<KittenModel, List<Fake>> =
            mapOf(NANO to nano, PICO to pico, MINI to mini, KOKORO to kokoro).mapValues { it.value + shared },
        freeSpace: Long = Long.MAX_VALUE, timeout: Duration = 30.seconds,
    ) = ModelStore(root, revision, files.mapValues { (_, fakes) -> fakes.map { it.file } }, timeout) { freeSpace }

    private fun write(data: ByteArray, path: String) =
        File(root, path).apply { parentFile!!.mkdirs() }.writeBytes(data)

    private fun names(path: String) = File(root, path).list().orEmpty().sorted()
    private fun size(path: String) = File(root, path).length().toInt()

    private fun assertWhole(files: List<Fake>, revision: String = "r1") =
        files.forEach { assertArrayEquals(it.name, it.data, File(root, "$revision/${it.name}").readBytes()) }

    private suspend fun assertDownloadFails(part: String = "", body: suspend () -> Unit) {
        val message = assertThrows<KittenException.Download> { body() }.message!!
        assertTrue(message, part in message)
    }
}

/** Fails rather than hangs. Not on one thread, so that the calls really meet. */
private fun test(body: suspend CoroutineScope.() -> Unit) =
    runBlocking { withTimeout(120.seconds) { withContext(Dispatchers.Default) { supervisorScope { body() } } } }

private suspend fun until(condition: () -> Boolean) = withTimeout(30.seconds) {
    while (!condition()) delay(1.milliseconds)
}

private suspend inline fun <reified E : Throwable> assertThrows(crossinline body: suspend () -> Unit): E {
    try {
        body()
    } catch (e: Throwable) {
        if (e is E) return e
        throw e
    }
    fail("${E::class.simpleName} expected")
    error("not reached")
}

/** Whether a thread is computing a checksum. */
private fun isChecking() = Thread.getAllStackTraces().values.any { stack ->
    stack.any { "ModelStore" in it.className && "sha256" in it.methodName }
}

private fun hex(bytes: ByteArray) = bytes.joinToString("") { "%02x".format(it) }

/** A small file in the place of one of a model. */
private class Fake(val name: String, size: Int, seed: Int = 0) {
    val data = Random(name.hashCode() + seed).nextBytes(size)
    val file = ModelFile(name, size.toLong(), hex(MessageDigest.getInstance("SHA-256").digest(data)))
}

/** A file that cannot become longer than 250,000 bytes. */
private class SmallDisk(file: File, append: Boolean) : FileOutputStream(file, append) {
    private var free = 250_000 - (if (append) file.length().toInt() else 0)

    override fun write(block: ByteArray, offset: Int, count: Int) {
        super.write(block, offset, minOf(count, free))
        if (count > free) throw IOException("No space left on device")
        free -= count
    }
}

private class ProgressLog(private val all: MutableList<DownloadProgress> = CopyOnWriteArrayList()) :
    List<DownloadProgress> by all {
    fun add(progress: DownloadProgress) {
        all.add(progress)
    }

    val neverFalls get() = zipWithNext().all { (a, b) -> a.received <= b.received }
}
