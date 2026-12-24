package io.github.whyisitworking.kittenoxide

import android.content.Context
import android.os.Process
import androidx.test.platform.app.InstrumentationRegistry
import io.github.whyisitworking.kittenoxide.KittenModel.NANO
import io.github.whyisitworking.kittenoxide.KittenModel.PICO
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.toList
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.util.UUID
import kotlin.time.Duration.Companion.milliseconds

/** The assets of the tests have pico in the folder `models`. */
class AssetsTest {
    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext
    private val names = listOf("en_frontend.ktf", "pico.ktw", "pico_en.ktv")
    private val root = File(context.noBackupFilesDir, "kitten-oxide")
    private val ofThisVersion =
        File(root, "assets-${context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime}")
    private val folder = File(ofThisVersion, UUID.nameUUIDFromBytes("models".toByteArray()).toString())

    @Before @After fun cleanUp() {
        root.deleteRecursively()
    }

    @Test fun copiesOnce() = test {
        val files = PICO.fromAssets(context, "models")
        assertEquals(File(folder, "pico"), files.path)
        assertWhole()
        KittenTts.open(context, files).use { assertTrue(it.stream("Hello.").toList().isNotEmpty()) }

        folder.listFiles()!!.forEach { assertTrue(it.setLastModified(1_000_000)) }
        assertEquals(files.path, PICO.fromAssets(context, "models").path)
        assertEquals(listOf(1_000_000L, 1_000_000L, 1_000_000L), folder.listFiles()!!.map { it.lastModified() })
    }

    /** The app was killed while it copied. */
    @Test fun replacesALeftoverPart() = test {
        folder.mkdirs()
        RandomAccessFile(File(folder, "pico.ktw.part"), "rw").use { it.setLength(50_000_000) } // longer than the model
        PICO.fromAssets(context, "models")
        assertWhole()
    }

    @Test fun missingAsset() = test {
        assertEquals("nano.ktw", assertThrows<KittenException.ModelMissing> { NANO.fromAssets(context, "models") }.file)
        assertEquals("pico.ktw", assertThrows<KittenException.ModelMissing> { PICO.fromAssets(context) }.file)
        assertEquals(emptyList<File>(), folder.listFiles().orEmpty().toList())
    }

    /** Downloaded models are in the same folder. */
    @Test fun deletesCopiesOfOlderVersionsOnly() = test {
        for (name in listOf("assets-1/pico.ktw", "assets-1/nano.ktw.part", "9672350e/pico.ktw")) {
            File(root, name).apply { parentFile!!.mkdirs() }.writeText("old")
        }
        PICO.fromAssets(context, "models")
        assertEquals(listOf("9672350e", ofThisVersion.name, "assets.lock"), root.list()!!.sorted())
        assertTrue(File(root, "9672350e/pico.ktw").exists())
    }

    /** As the comment on `fromAssets` says, for an app that does not call it any more. */
    @Test fun appDeletesTheCopies() = test {
        PICO.fromAssets(context, "models")
        File(root, "9672350e").mkdirs()
        File(context.noBackupFilesDir, "kitten-oxide")
            .listFiles { file -> file.name.startsWith("assets-") }
            ?.forEach { it.deleteRecursively() }
        assertEquals(listOf("9672350e", "assets.lock"), root.list()!!.sorted())
        PICO.fromAssets(context, "models")
        assertWhole()
    }

    /** Otherwise a phone that is nearly full could never copy the new ones. */
    @Test fun deletesOldCopiesFirst() = test {
        val old = File(root, "assets-1/pico.ktw").apply { parentFile!!.mkdirs() }
        old.writeText("old")
        assertThrows<KittenException.ModelMissing> { NANO.fromAssets(context, "models") }
        assertFalse(old.exists())
    }

    @Test fun foldersAreKeptApart() = test {
        PICO.fromAssets(context, "models")
        for (other in listOf("", ".", "..", "other", "models/other", "../models", "猫".repeat(100))) {
            assertThrows<KittenException.ModelMissing> { PICO.fromAssets(context, other) }
        }
        assertWhole()
        assertEquals(listOf(ofThisVersion.name, "assets.lock"), root.list()!!.sorted())
    }

    @Test fun twoProcesses() = test {
        repeat(5) {
            root.deleteRecursively()
            val other = async(Dispatchers.IO) {
                context.contentResolver.call(OtherProcess.address, "copy", null, null)!!
            }
            PICO.fromAssets(context, "models")
            assertWhole()
            val result = other.await()
            assertNotEquals(Process.myPid(), result.getInt("process"))
            assertNull(result.getString("error"))
            assertWhole()
        }
    }

    @Test fun severalAtOnce() = test {
        List(4) { async { PICO.fromAssets(context, "models") } }.awaitAll()
        assertWhole()
    }

    @Test fun cancelled() = test {
        val copy = async { PICO.fromAssets(context, "models") }
        while (File(folder, "pico.ktw.part").length() == 0L) delay(1.milliseconds)
        copy.cancel()
        assertThrows<CancellationException> { copy.await() }
        assertFalse(File(folder, "pico.ktw").exists())
        PICO.fromAssets(context, "models")
        assertWhole()
    }

    @Test fun cannotCopy() = test {
        root.writeText("a file where the folder should be")
        assertThrows<KittenException.Storage> { PICO.fromAssets(context, "models") }
    }

    private fun assertWhole() {
        assertEquals(names, folder.list()!!.sorted())
        for (name in names) assertArrayEquals(name, checksum(File(models, name)), checksum(File(folder, name)))
    }

    /** The files are too large for the memory of a small device. */
    private fun checksum(file: File): ByteArray {
        val digest = MessageDigest.getInstance("SHA-256")
        file.forEachBlock { block, size -> digest.update(block, 0, size) }
        return digest.digest()
    }
}
