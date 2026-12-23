package io.github.whyisitworking.kittenoxide.download

import io.github.whyisitworking.kittenoxide.KittenModel
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File
import java.security.DigestInputStream
import java.security.MessageDigest

class ReleasedFilesTest {
    @Test fun sizesAndSource() {
        assertEquals(95_324_080, KittenModel.NANO.downloadSize)
        assertEquals(55_120_656, KittenModel.PICO.downloadSize)
        assertEquals(355_001_888, KittenModel.MINI.downloadSize)
        assertEquals(363_938_320, KittenModel.KOKORO.downloadSize)
        assertEquals(
            "https://huggingface.co/gareeeb/kitten-oxide/resolve/9672350e9a2836e80733143200a02042ee682576/tts/",
            DEFAULT_SOURCE,
        )
    }

    @Test fun everyModelHasItsThreeFiles() {
        for (model in KittenModel.entries) {
            val name = model.name.lowercase()
            assertEquals(
                listOf("$name.ktw", "${name}_en.ktv", "en_frontend.ktf"), RELEASED_FILES.getValue(model).map { it.name })
        }
    }

    /** The models that the other tests use are those of the release. */
    @Test fun hashes() {
        for (file in RELEASED_FILES.values.flatten().toSet()) {
            val model = File(System.getProperty("kitten.models")!!, file.name)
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
