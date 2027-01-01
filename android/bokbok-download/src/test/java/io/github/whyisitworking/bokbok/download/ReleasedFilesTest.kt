package io.github.whyisitworking.bokbok.download

import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.ChatterboxModel
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.security.DigestInputStream
import java.security.MessageDigest

class ReleasedFilesTest {
    @Test fun sizesAndSource() {
        assertEquals(95_324_080, BokbokModel.NANO.downloadSize)
        assertEquals(55_120_656, BokbokModel.PICO.downloadSize)
        assertEquals(355_001_888, BokbokModel.MINI.downloadSize)
        assertEquals(363_938_320, BokbokModel.KOKORO.downloadSize)
        assertEquals(
            "https://huggingface.co/gareeeb/bokbok/resolve/8cb18b33b15fb17d4943ba6b1e1ab46e2100ef07/tts/",
            DEFAULT_SOURCE,
        )
    }

    @Test fun everyModelHasItsThreeFiles() {
        for (model in BokbokModel.entries) {
            val name = model.name.lowercase()
            assertEquals(
                listOf("$name.ktw", "${name}_en.ktv", "en_frontend.ktf"), RELEASED_FILES.getValue(model).map { it.name })
        }
    }

    @Test fun chatterboxNano() {
        assertEquals(
            listOf("chatterbox_nano.ktw", "chatterbox_nano.cbv"),
            RELEASED_CHATTERBOX_FILES.getValue(ChatterboxModel.NANO).map { it.name },
        )
        assertEquals(494, ChatterboxModel.NANO.downloadSize / 1_000_000)
    }

    @Test fun chatterboxTurbo() {
        assertEquals(
            listOf("chatterbox_turbo.ktw", "chatterbox_turbo.cbv"),
            RELEASED_TURBO_FILES.getValue(ChatterboxModel.TURBO).map { it.name },
        )
        assertEquals(768, ChatterboxModel.TURBO.downloadSize / 1_000_000)
    }

    @Test fun cloning() {
        assertEquals(listOf("chatterbox_nano_clone.ktw"), RELEASED_CLONING_FILES.getValue(ChatterboxCloning).map { it.name })
        assertEquals(268, ChatterboxCloning.downloadSize / 1_000_000)
    }

    /** The models that the other tests use are those of the release. */
    @Test fun hashes() = check(RELEASED_FILES.values.flatten().toSet())

    /** Its files are large, so they need not be there, except for a release. */
    @Test fun hashesOfChatterbox() {
        val files = (RELEASED_CHATTERBOX_FILES.values + RELEASED_CLONING_FILES.values).flatten()
        val isRelease = System.getProperty("bokbok.allModels").toBoolean()
        assumeTrue("its files", isRelease || files.all { File(System.getProperty("bokbok.models")!!, it.name).exists() })
        check(files)
    }

    /** As for [hashesOfChatterbox]. */
    @Test fun hashesOfTurbo() {
        val files = RELEASED_TURBO_FILES.values.flatten()
        val isRelease = System.getProperty("bokbok.allModels").toBoolean()
        val models = System.getProperty("bokbok.models")!!
        assumeTrue("its files", isRelease || files.all { File(models, it.name).exists() })
        check(files)
    }

    private fun check(files: Collection<ModelFile>) {
        for (file in files) {
            val model = File(System.getProperty("bokbok.models")!!, file.name)
            val digest = MessageDigest.getInstance("SHA-256")
            val size = DigestInputStream(model.inputStream(), digest).use { input ->
                val block = ByteArray(1 shl 16)
                generateSequence { input.read(block).takeIf { it >= 0 } }.sumOf { it.toLong() }
            }
            assertEquals(file.name, file.size, size)
            assertEquals(file.name, file.sha256, digest.digest().joinToString("") { "%02x".format(it) })
        }
    }
}
