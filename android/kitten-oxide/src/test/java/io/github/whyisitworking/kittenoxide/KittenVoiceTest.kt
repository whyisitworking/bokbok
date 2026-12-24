package io.github.whyisitworking.kittenoxide

import io.github.whyisitworking.kittenoxide.KittenVoice.Accent
import io.github.whyisitworking.kittenoxide.KittenVoice.Gender
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class KittenVoiceTest {
    /** As in the voice files, whose order the engine keeps. The tests on a device ask the engine itself. */
    @Test fun sameVoicesAsTheFiles() {
        val folder = File(System.getenv("KT_MODELS") ?: "../../engine/models")
        val present = KittenModel.entries.filter { File(folder, "${it.name.lowercase()}_en.ktv").exists() }
        assumeTrue("no models in $folder", present.isNotEmpty())
        for (model in present) {
            val names = voiceNames(File(folder, "${model.name.lowercase()}_en.ktv"))
            assertEquals(names, model.voices.map { it.name })
        }
    }

    @Test fun details() {
        fun count(model: KittenModel, gender: Gender, accent: Accent?) =
            model.voices.count { it.gender == gender && it.accent == accent }
        for ((model, female, male) in listOf(
            Triple(KittenModel.NANO, 6, 4), Triple(KittenModel.PICO, 2, 2), Triple(KittenModel.MINI, 7, 4),
        )) {
            assertEquals(female, count(model, Gender.FEMALE, null))
            assertEquals(male, count(model, Gender.MALE, null))
            assertEquals(female + male, model.voices.size)
        }
        assertEquals(11, count(KittenModel.KOKORO, Gender.FEMALE, Accent.AMERICAN))
        assertEquals(9, count(KittenModel.KOKORO, Gender.MALE, Accent.AMERICAN))
        assertEquals(4, count(KittenModel.KOKORO, Gender.FEMALE, Accent.BRITISH))
        assertEquals(4, count(KittenModel.KOKORO, Gender.MALE, Accent.BRITISH))
        assertEquals(28, KittenModel.KOKORO.voices.size)
        for (model in KittenModel.entries) assertTrue(model.voices.distinctBy { it.name } == model.voices)
    }

    @Test fun mixes() {
        val voices = listOf("Eleanor", "otis")
        for ((mix, sent) in listOf(
            "eleanor" to "Eleanor", "OTIS+eleanor" to "otis+Eleanor", " otis +\notis " to "otis+otis",
            "otis:70+eleanor:30" to "otis:70.0+Eleanor:30.0", "otis: .5 + eleanor :1000" to "otis:0.5+Eleanor:1000.0",
        )) {
            assertEquals(sent, checkedVoice(mix, voices))
        }
        fun blamed(mix: String) =
            assertThrows(KittenException.UnknownVoice::class.java) { checkedVoice(mix, voices) }.voice
        for ((mix, blamed) in listOf(
            "otis+nobody" to "nobody", "nobody:0+otis:1" to "nobody", "otis+" to "", "" to "",
        )) {
            assertEquals(blamed, blamed(mix))
        }
        val shares = listOf("", "0", "-1", "1001", "1e2", "NaN", "0x10", "7f", "1:2", "1,5")
        for (mix in shares.map { "otis:1+eleanor:$it" } + "otis:70+eleanor" + "otis+eleanor:30") {
            assertEquals(mix, blamed(mix))
        }
    }

    @Test fun equality() {
        val voice = KittenVoice("one", Gender.FEMALE, Accent.BRITISH)
        assertEquals(voice, KittenVoice("one", Gender.FEMALE, Accent.BRITISH))
        assertEquals(voice.hashCode(), KittenVoice("one", Gender.FEMALE, Accent.BRITISH).hashCode())
        for (other in listOf(
            KittenVoice("two", Gender.FEMALE, Accent.BRITISH), KittenVoice("one", Gender.MALE, Accent.BRITISH),
            KittenVoice("one", Gender.FEMALE, null), "one",
        )) {
            assertNotEquals(voice, other)
        }
    }

    /** The layout is in rust/src/voices.rs. */
    private fun voiceNames(file: File): List<String> = file.inputStream().use { input ->
        val header = ByteArray(16).also { assertEquals(it.size, input.read(it)) }
        List(ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN).getInt(4)) {
            val record = ByteArray(48).also { assertEquals(it.size, input.read(it)) }
            record.takeWhile { it != 0.toByte() }.toByteArray().decodeToString()
        }
    }
}
