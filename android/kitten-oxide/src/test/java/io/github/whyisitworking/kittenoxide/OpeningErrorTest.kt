package io.github.whyisitworking.kittenoxide

import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

class OpeningErrorTest {
    private val files = KittenModelFiles(File("/a: b/nano"))

    @Test fun damage() {
        for (reason in listOf("nano.ktw: not a KTW1 file", "nano_en.ktv: bad voices header")) {
            assertSame(KittenException.ModelDamaged(reason), files.openingError("/a: b/$reason"))
        }
    }

    /** The files may be good: whoever takes this for damage deletes them, and downloads them again. */
    @Test fun nothingWrongWithTheFiles() {
        for (reason in listOf(
            "nano.ktw: Too many open files (os error 24)", "en_frontend.ktf: Out of memory (os error 12)",
        )) {
            assertSame(KittenException.Engine(reason), files.openingError("/a: b/$reason"))
        }
        val noThread = "cannot start a worker thread: Try again (os error 11)"
        assertSame(KittenException.Engine(noThread), files.openingError(noThread))
    }

    private fun assertSame(expected: KittenException, actual: KittenException) {
        assertEquals(expected.javaClass, actual.javaClass)
        assertEquals(expected.message, actual.message)
    }
}
