package io.github.whyisitworking.bokbok.app

import androidx.test.platform.app.InstrumentationRegistry
import io.github.whyisitworking.bokbok.app.voice.DEFAULT_VOICE
import io.github.whyisitworking.bokbok.app.voice.EngineFault
import io.github.whyisitworking.bokbok.app.voice.EngineOptions
import io.github.whyisitworking.bokbok.app.voice.LibraryEngines
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.SAMPLE_RATE
import io.github.whyisitworking.bokbok.app.voice.builtInVoices
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class EngineTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val engines = LibraryEngines(context, context.noBackupFilesDir)
    private val options = EngineOptions()

    @Test fun speaksWithTheWordsAtTheirPlaces() = runBlocking {
        val text = "Hello there. It works."
        val pieces = engines.get(DEFAULT_VOICE, options).stream(text, DEFAULT_VOICE, 1f).toList()
        assertTrue(pieces.sumOf { it.samples.size } > SAMPLE_RATE)
        assertEquals("Hello", text.substring(pieces.first().words.first().source).trim())
        assertTrue(pieces.last().words.last().end <= pieces.sumOf { it.samples.size })
    }

    @Test fun aNewerTextEndsTheOneBefore() = runBlocking {
        val engine = engines.get(DEFAULT_VOICE, options)
        val long = "This is a sentence of a long text. ".repeat(40)
        var fault: EngineFault? = null
        try {
            engine.stream(long, DEFAULT_VOICE, 1f).collect { engine.stream("Short.", DEFAULT_VOICE, 1f).collect() }
        } catch (e: EngineFault) { fault = e }
        assertEquals(EngineFault.Kind.REPLACED, fault?.kind)
    }

    @Test fun saysThatAModelIsMissing() = runBlocking {
        val nano = builtInVoices(Model.NANO).first()
        val fault = runCatching { engines.get(nano, options) }.exceptionOrNull() as EngineFault
        assertEquals(EngineFault.Kind.MISSING, fault.kind)
    }

    @After fun close() = runBlocking { engines.close() }
}
