package io.github.whyisitworking.bokbok

import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

// As in bokbok.h.
private const val OTHER = 1
private const val FILE = 2
private const val RECORDING = 7

class ModelErrorTest {
    private val files = BokbokModelFiles(File("/a: b/nano")).files

    @Test fun damage() {
        for (reason in listOf(
            "nano.ktw: not a KTW1 file", "nano_en.ktv: bad voices header", "nano.ktw: the model made no valid sound",
        )) {
            assertSame(BokbokException.ModelDamaged(reason), files.modelError("/a: b/$reason", ERROR_DAMAGED_FILE))
        }
        // The kind decides, not the words.
        assertSame(BokbokException.ModelDamaged("new"), files.modelError("new", ERROR_DAMAGED_FILE))
    }

    /** The files may be good: whoever takes this for damage deletes them, and downloads them again. */
    @Test fun nothingWrongWithTheFiles() {
        for (reason in listOf(
            "nano.ktw: Too many open files (os error 24)", "en_frontend.ktf: Out of memory (os error 12)",
            "nano.ktw: something new",
        )) {
            assertSame(BokbokException.Engine(reason), files.modelError("/a: b/$reason", FILE))
        }
        val noThread = "cannot start a worker thread: Try again (os error 11)"
        assertSame(BokbokException.Engine(noThread), files.modelError(noThread, OTHER))
    }

    @Test fun theGpuIsNotTheModel() =
        assertSame(BokbokException.AcceleratorFailed("no GPU"), files.modelError("no GPU", ERROR_ACCELERATOR))

    @Test fun makingAVoice() {
        val cloning = ChatterboxCloningFiles(File("/a: b/clone.ktw"))
        val voice = File("/voices/me.cbv")
        fun check(expected: BokbokException, message: String, kind: Int) =
            assertSame(expected, cloning.makingError(message, kind, voice))
        val short = "the recording has 3.0 seconds, but more than 5 are needed"
        check(BokbokException.Recording(short), short, RECORDING)
        val full = "No space left on device (os error 28)"
        check(BokbokException.Storage("me.cbv: $full"), "/voices/me.cbv: $full", FILE)
        check(BokbokException.Engine("clone.ktw: $full"), "/a: b/clone.ktw: $full", FILE)
        check(BokbokException.ModelDamaged("clone.ktw: bad"), "/a: b/clone.ktw: bad", ERROR_DAMAGED_FILE)
        check(BokbokException.Engine("a voice needs a name"), "a voice needs a name", OTHER)
    }

    private fun assertSame(expected: BokbokException, actual: BokbokException) {
        assertEquals(expected.javaClass, actual.javaClass)
        assertEquals(expected.message, actual.message)
    }
}
