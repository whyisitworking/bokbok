package io.github.whyisitworking.bokbok.app

import org.junit.Assert.assertEquals
import org.junit.Test

class ReportTest {
    @Test fun `holds only what the person agreed to`() {
        assertEquals("""{"kind":"HARMFUL","words":"It says \"x\"\nand more","version":"1.0"}""", reportJson(Report(ReportKind.HARMFUL, "It says \"x\"\nand more", null), "1.0"))
        assertEquals("""{"kind":"OTHER","words":"","version":"1.0","text":"Hi"}""", reportJson(Report(ReportKind.OTHER, "", "Hi"), "1.0"))
    }
}
