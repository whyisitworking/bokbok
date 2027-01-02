package io.github.whyisitworking.bokbok.app

import org.junit.Assert.assertEquals
import org.junit.Test

class ReportTest {
    @Test fun `holds only what the person agreed to`() {
        assertEquals("""{"fields":{"kind":{"stringValue":"HARMFUL"},"words":{"stringValue":"It says \"x\"\nand more"},"version":{"stringValue":"1.0"}}}""", reportJson(Report(ReportKind.HARMFUL, "It says \"x\"\nand more", null), "1.0"))
        assertEquals("""{"fields":{"kind":{"stringValue":"OTHER"},"words":{"stringValue":""},"version":{"stringValue":"1.0"},"text":{"stringValue":"Hi"}}}""", reportJson(Report(ReportKind.OTHER, "", "Hi"), "1.0"))
    }
}
