package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.ui.parts.clock
import io.github.whyisitworking.bokbok.app.ui.parts.computing
import io.github.whyisitworking.bokbok.app.ui.parts.speedText
import kotlin.time.Duration.Companion.seconds
import org.junit.Assert.assertEquals
import org.junit.Test

class WordsTest {
    @Test fun `times are short`() {
        assertEquals(listOf("0:00", "0:03", "12:02", "1:02:03"), listOf(0, 3, 722, 3723).map { clock(it.seconds) })
        assertEquals(listOf("0.1", "0.2", "1.4", "12"), listOf(0.01, 0.2, 1.44, 12.4).map { computing(it.seconds) })
        assertEquals(listOf("1.0", "1.2", "0.7"), listOf(1f, 1.2f, 0.7f).map(::speedText))
    }
}
