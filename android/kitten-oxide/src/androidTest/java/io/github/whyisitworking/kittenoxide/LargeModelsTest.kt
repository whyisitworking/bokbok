package io.github.whyisitworking.kittenoxide

import android.content.Context
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.flow.toList
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

/** mini and Kokoro from their real files, on the CPU. Gradle puts these onto the device and takes them off again. */
class LargeModelsTest {
    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun mini() = speaks(KittenModel.MINI, voices = 11)

    @Test fun kokoro() = speaks(KittenModel.KOKORO, voices = 28)

    private fun speaks(model: KittenModel, voices: Int) = test {
        val files = KittenModelFiles(File("/data/local/tmp/kitten-oxide-models", model.name.lowercase()))
        KittenTts.open(context, files).use { tts ->
            Log.i("KittenTest", "$model: ${tts.voices}")
            assertEquals(voices, tts.voices.size)
            val piece = tts.stream("Hello there.").toList().single()
            val samples = piece.samples
            assertEquals(listOf("Hello", "there."), piece.words.map { it.text })
            assertTrue("${samples.size}", samples.size > KittenTts.SAMPLE_RATE / 4)
            assertTrue(samples.maxOf(::abs) > 0.05f)
        }
    }
}
