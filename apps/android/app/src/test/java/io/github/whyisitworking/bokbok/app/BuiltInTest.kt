package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.voice.DEFAULT_VOICE
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import io.github.whyisitworking.bokbok.app.voice.builtInVoices
import io.github.whyisitworking.bokbok.app.voice.findVoice
import io.github.whyisitworking.bokbok.app.voice.isBritish
import org.junit.Assert.assertEquals
import org.junit.Test

class BuiltInTest {
    @Test fun `voices have the names a person reads`() {
        assertEquals(listOf("Otis", "Eleanor", "Edith", "Frank").sorted(), builtInVoices(Model.PICO).map { it.label }.sorted())
        assertEquals(28, builtInVoices(Model.KOKORO).size)
        assertEquals("Heart", builtInVoices(Model.KOKORO).first().label)
        assertEquals(8, builtInVoices(Model.KOKORO).count { it.isBritish })
        assertEquals("Chatterbox", builtInVoices(Model.CHATTERBOX).single().label)
    }

    @Test fun `a deleted voice becomes Otis`() {
        assertEquals("Heart · Kokoro", findVoice("KOKORO/af_heart", emptyList()).title)
        assertEquals(DEFAULT_VOICE, findVoice("CHATTERBOX/own-1", emptyList()))
        assertEquals(DEFAULT_VOICE, findVoice(null, emptyList()))
    }

    @Test fun `an own voice is found again with Turbo`() {
        val me = Voice(Model.CHATTERBOX, "own-1", "Me", "own-1.cbv")
        assertEquals(me.copy(model = Model.TURBO), findVoice("TURBO/own-1", listOf(me)))
    }
}
