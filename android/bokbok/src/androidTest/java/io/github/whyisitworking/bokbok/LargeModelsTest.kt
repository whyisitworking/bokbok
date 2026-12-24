package io.github.whyisitworking.bokbok

import android.content.Context
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.flow.toList
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/** nano, mini and Kokoro from their real files, on the CPU. */
class LargeModelsTest {
    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun nano() = speaks(BokbokModel.NANO, voices = 10)

    @Test fun mini() = speaks(BokbokModel.MINI, voices = 11)

    @Test fun kokoro() = speaks(BokbokModel.KOKORO, voices = 28)

    private fun speaks(model: BokbokModel, voices: Int) = test {
        BokbokTts.open(context, large(model)).use { tts ->
            Log.i("BokbokTest", "$model: ${tts.voices}")
            assertEquals(voices, tts.voices.size)
            assertEquals(tts.voices, model.voices.map { it.name })
            val piece = tts.stream("Hello there.").toList().single()
            val samples = piece.samples
            assertEquals(listOf("Hello", "there."), piece.words.map { it.text })
            assertTrue("${samples.size}", samples.size > BokbokTts.SAMPLE_RATE / 4)
            assertTrue(samples.maxOf(::abs) > 0.05f)
        }
    }
}
