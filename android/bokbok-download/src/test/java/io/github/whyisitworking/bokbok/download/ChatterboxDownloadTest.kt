package io.github.whyisitworking.bokbok.download

import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.ChatterboxModel
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest

/** Chatterbox Nano next to the other models. How a download goes is in [ModelStoreTest]. */
class ChatterboxDownloadTest {
    @get:Rule val folder = TemporaryFolder()
    private val app get() = folder.root
    private val contents = listOf(
        "nano.ktw", "nano_en.ktv", "chatterbox_nano.ktw", "chatterbox_nano.cbv", "chatterbox_nano_clone.ktw",
    ).associateWith { name -> ByteArray(10_000 + name.length) { (it * name.length).toByte() } }
    private val server = TestServer { request -> TestServer.Response.file(contents.getValue(request.name), request) }

    @After fun close() = server.close()

    private fun files(vararg names: String) = names.map { name ->
        val sum = MessageDigest.getInstance("SHA-256").digest(contents.getValue(name))
        ModelFile(name, contents.getValue(name).size.toLong(), sum.joinToString("") { "%02x".format(it) })
    }

    private val kitten by lazy {
        ModelStore(File(app, "bokbok"), "r1", mapOf(BokbokModel.NANO to files("nano.ktw", "nano_en.ktv")), ::modelFiles)
    }
    private val chatterbox by lazy {
        val files = files("chatterbox_nano.ktw", "chatterbox_nano.cbv")
        ModelStore(File(app, "bokbok-chatterbox"), "r1", mapOf(ChatterboxModel.NANO to files), ::chatterboxFiles)
    }

    private val cloning by lazy {
        val files = mapOf(ChatterboxCloning to files("chatterbox_nano_clone.ktw"))
        ModelStore(File(app, "bokbok-chatterbox-cloning"), "r1", files, ::cloningFiles)
    }

    private suspend fun downloadBoth() {
        kitten.download(BokbokModel.NANO, server.url)
        chatterbox.download(ChatterboxModel.NANO, server.url)
    }

    /** As version 0.1.0 has left them: the files of KittenTTS nano and the shared one, at the revision of that release. */
    @Test fun anUpdateKeepsWhatWasDownloaded() = runBlocking {
        val released = File(app, "bokbok/8cb18b33b15fb17d4943ba6b1e1ab46e2100ef07").apply { mkdirs() }
        for ((name, size) in listOf("nano.ktw" to 65_449_024L, "nano_en.ktv" to 5_222_896L, "en_frontend.ktf" to 24_652_160L)) {
            RandomAccessFile(File(released, name), "rw").use { it.setLength(size) }
        }
        assertFalse(chatterboxStore(app, ChatterboxModel.NANO).isDownloaded(ChatterboxModel.NANO))
        // Deletes every folder it does not know, so it must have one of its own.
        ChatterboxModel.NANO.deleteWithVoices(app, chatterboxStore(app, ChatterboxModel.NANO))
        assertTrue(store(app).isDownloaded(BokbokModel.NANO))
        assertEquals(3, released.list()!!.size)
    }

    /** With the folder, revision, names and sizes of version 0.2.0. Turbo has a folder and a revision of its own. */
    @Test fun chatterboxNanoAndTurboDoNotDisturbEachOther() = runBlocking {
        fun put(folder: File, vararg files: Pair<String, Long>) {
            folder.mkdirs()
            for ((name, size) in files) RandomAccessFile(File(folder, name), "rw").use { it.setLength(size) }
        }
        val nano = chatterboxStore(app, ChatterboxModel.NANO)
        val turbo = chatterboxStore(app, ChatterboxModel.TURBO)
        val nanoFolder = File(app, "bokbok-chatterbox/edd0471bbb6f4c502b8f03ea60d6f427ff82d2ba")
        val turboFolder = File(app, "bokbok-chatterbox-turbo/$TURBO_REVISION")
        put(nanoFolder, "chatterbox_nano.ktw" to 494_047_232L, "chatterbox_nano.cbv" to 165_440L)
        assertTrue(nano.isDownloaded(ChatterboxModel.NANO))
        assertFalse(turbo.isDownloaded(ChatterboxModel.TURBO))
        val turboFiles = RELEASED_TURBO_FILES.getValue(ChatterboxModel.TURBO).map { it.name to it.size }
        put(turboFolder, *turboFiles.toTypedArray())
        assertTrue(turbo.isDownloaded(ChatterboxModel.TURBO))
        ChatterboxModel.TURBO.deleteWithVoices(app, turbo)
        assertTrue(nano.isDownloaded(ChatterboxModel.NANO))
        put(turboFolder, *turboFiles.toTypedArray())
        ChatterboxModel.NANO.deleteWithVoices(app, nano)
        assertFalse(nano.isDownloaded(ChatterboxModel.NANO))
        assertTrue(turbo.isDownloaded(ChatterboxModel.TURBO))
    }

    @Test fun bothNanosAtOnce() = runBlocking {
        val kittenFiles = async { kitten.download(BokbokModel.NANO, server.url).path }
        val chatterboxFiles = async { chatterbox.download(ChatterboxModel.NANO, server.url).path }
        assertEquals(
            listOf(File(app, "bokbok/r1/nano"), File(app, "bokbok-chatterbox/r1/chatterbox_nano")),
            awaitAll(kittenFiles, chatterboxFiles),
        )
        for ((name, data) in contents - "chatterbox_nano_clone.ktw") {
            val root = if (name.startsWith("chatterbox")) "bokbok-chatterbox" else "bokbok"
            assertArrayEquals(name, data, File(app, "$root/r1/$name").readBytes())
        }
    }

    @Test fun deletingOneKindKeepsTheOther() = runBlocking {
        downloadBoth()
        ChatterboxModel.NANO.deleteWithVoices(app, chatterbox)
        assertTrue(kitten.isDownloaded(BokbokModel.NANO))
        assertFalse(chatterbox.isDownloaded(ChatterboxModel.NANO))
        downloadBoth()
        kitten.deleteDownload(BokbokModel.NANO)
        assertFalse(kitten.isDownloaded(BokbokModel.NANO))
        assertTrue(chatterbox.isDownloaded(ChatterboxModel.NANO))
    }

    @Test fun whatMakesVoicesComesAndGoesAlone() = runBlocking {
        assertFalse(cloningStore(app).isDownloaded(ChatterboxCloning))
        downloadBoth()
        assertFalse(cloning.isDownloaded(ChatterboxCloning))
        val file = cloning.download(ChatterboxCloning, server.url).path
        assertEquals(File(app, "bokbok-chatterbox-cloning/r1/chatterbox_nano_clone.ktw"), file)
        assertArrayEquals(contents.getValue(file.name), file.readBytes())
        ChatterboxModel.NANO.deleteWithVoices(app, chatterbox)
        assertTrue(cloning.isDownloaded(ChatterboxCloning))
        downloadBoth()
        cloning.deleteDownload(ChatterboxCloning)
        assertFalse(file.exists())
        assertTrue(chatterbox.isDownloaded(ChatterboxModel.NANO))
    }

    @Test fun deletingNanoDeletesItsVoices() = runBlocking {
        downloadBoth()
        val prepared = File(app, "bokbok-chatterbox-voices/1-2").apply { mkdirs() }
        File(prepared, "voice.prefix").writeText("a voice")
        kitten.deleteDownload(BokbokModel.NANO)
        assertTrue(File(prepared, "voice.prefix").exists())
        ChatterboxModel.NANO.deleteWithVoices(app, chatterbox)
        assertFalse(prepared.parentFile!!.exists())
        ChatterboxModel.NANO.deleteWithVoices(app, chatterbox) // there is nothing left
    }
}
