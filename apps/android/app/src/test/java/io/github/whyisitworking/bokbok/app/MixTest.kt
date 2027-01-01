package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.ui.voice.mixName
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.builtInVoices
import org.junit.Assert.assertEquals
import org.junit.Test

class MixTest {
    @Test fun `a mix in the library's words`() {
        val (eleanor, otis) = listOf("eleanor", "otis").map { name -> builtInVoices(Model.NANO).first { it.name == name } }
        assertEquals("eleanor:70+otis:30", mixName(eleanor, otis, 30))
        assertEquals("eleanor:50+otis:50", mixName(eleanor, otis, 50))
    }
}
