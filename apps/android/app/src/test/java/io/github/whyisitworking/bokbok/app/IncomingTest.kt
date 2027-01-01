package io.github.whyisitworking.bokbok.app

import android.content.Intent
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class IncomingTest {
    @Test fun `selected text plays, shared text waits`() {
        val selected = incoming(Intent.ACTION_PROCESS_TEXT, "Spin the wheel.", null, null, null) as Incoming.Text
        assertEquals("Spin the wheel.", selected.text); assertTrue(selected.playsAtOnce)
        assertFalse((incoming(Intent.ACTION_SEND, null, "Shared.", null, null) as Incoming.Text).playsAtOnce)
        assertNull(incoming(Intent.ACTION_SEND, null, "  ", null, null))
        assertNull(incoming(Intent.ACTION_VIEW, null, null, null, null))
    }
}
