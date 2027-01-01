package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.ui.recent.daysAgo
import java.time.LocalDateTime
import java.time.ZoneId
import org.junit.Assert.assertEquals
import org.junit.Test

class RecentWordsTest {
    @Test fun `days are those of the calendar`() {
        val zone = ZoneId.of("Europe/Berlin")
        fun at(text: String) = LocalDateTime.parse(text).atZone(zone).toInstant().toEpochMilli()
        assertEquals(0, daysAgo(at("2027-01-02T00:05"), at("2027-01-02T23:50"), zone))
        assertEquals(1, daysAgo(at("2027-01-01T23:55"), at("2027-01-02T00:05"), zone))
        assertEquals(2, daysAgo(at("2026-12-31T12:00"), at("2027-01-02T00:05"), zone))
    }
}
