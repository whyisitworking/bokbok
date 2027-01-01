package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.play.Sleep
import io.github.whyisitworking.bokbok.app.play.SleepClock
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SleepClockTest {
    @Test fun `counts only while it plays, then fades out`() = runTest {
        val player = FakePlayer(); val clock = SleepClock(backgroundScope, player)
        player.play(); clock.set(Sleep.Minutes(15)); runCurrent()
        advanceTimeBy(14.minutes + 30.seconds)
        assertEquals(Sleep.Minutes(1), clock.state.value)
        player.pause(); advanceTimeBy(60.minutes)
        assertEquals(Sleep.Minutes(1), clock.state.value)
        player.play(); advanceTimeBy(31.seconds)
        assertEquals("fadeOut", player.calls.last()); assertEquals(Sleep.Off, clock.state.value)
    }

    @Test fun `stops at the end of the chapter, once`() = runTest {
        val clock = SleepClock(backgroundScope, FakePlayer())
        assertFalse(clock.stopsAtChapterEnd())
        clock.set(Sleep.EndOfChapter)
        assertTrue(clock.stopsAtChapterEnd())
        assertEquals(Sleep.Off, clock.state.value); assertFalse(clock.stopsAtChapterEnd())
    }
}
