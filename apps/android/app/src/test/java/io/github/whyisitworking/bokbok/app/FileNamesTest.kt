package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.save.cleanFileName
import org.junit.Assert.assertEquals
import org.junit.Test

class FileNamesTest {
    @Test fun `names that every phone and computer takes`() {
        assertEquals("AC DC - live", cleanFileName("AC/DC - live", "Bokbok"))
        assertEquals("Welcome 🙂 back", cleanFileName(" Welcome 🙂 back... ", "Bokbok"))
        assertEquals("Bokbok", cleanFileName(" /// ", "Bokbok"))
        assertEquals(80, cleanFileName("a".repeat(300), "Bokbok").length)
        assertEquals("What Now", cleanFileName("What?\nNow", "Bokbok"))
    }
}
