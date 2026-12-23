package io.github.whyisitworking.kittenoxide

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds

class EndOfSoundTest {
    /** The time of the timestamps, which count from anywhere. */
    private val then = 7_000_000_000L

    /** Asks [end] every 20 ms, as the player does. */
    private val interval = 20.milliseconds
    private val end = EndOfSound(interval)

    /** Whether a speech that ends at the frame [at] has been heard, [age] after the output was at [frame]. */
    private fun EndOfSound.isHeard(at: Int, frame: Int, age: Duration) =
        isHeard(at, PlayedFrame(frame, then), now = then + age.inWholeNanoseconds)

    /** The same at the first look. */
    private fun heard(at: Int, frame: Int, age: Duration) = EndOfSound(interval).isHeard(at, frame, age)

    /** How long it takes until [look] says yes, up to 3 s. */
    private fun wait(look: () -> Boolean) = interval * (0..150).first { it == 150 || look() }

    @Test fun goesOnFromTheTimestamp() {
        // 2400 frames are 100 ms.
        assertFalse(heard(50_000, frame = 47_600, age = 99.milliseconds))
        assertTrue(heard(50_000, frame = 47_600, age = 100.milliseconds))
        assertTrue(heard(50_000, frame = 50_000, age = Duration.ZERO))
        // Some outputs say when a frame is going to be heard.
        assertFalse(heard(50_000, frame = 50_100, age = (-10).milliseconds))
    }

    /** A headset that is half a second behind: the short wait without a timestamp does not count. */
    @Test fun waitsForASlowOutput() {
        var frame = 38_000 - 480
        assertEquals(500.milliseconds, wait { frame += 480; end.isHeard(50_000, frame, age = Duration.ZERO) })
    }

    @Test fun missingTimestamp() {
        assertEquals(260.milliseconds, wait { end.isHeard(50_000, null, then) })
    }

    @Test fun staleTimestamp() {
        // Would have reached the end long ago.
        assertEquals(260.milliseconds, wait { end.isHeard(50_000, frame = 47_600, age = 3.seconds) })
    }

    @Test fun timestampGoesBackwards() {
        assertFalse(end.isHeard(50_000, frame = 49_500, age = 20.milliseconds))
        assertFalse(end.isHeard(50_000, frame = 49_400, age = 30.milliseconds)) // would be past the end
        assertTrue(end.isHeard(50_000, frame = 49_400, age = 30.milliseconds))
    }

    /** One bad timestamp, long after the beginning of the end, does not cut off a slow headset. */
    @Test fun timestampLostForAMoment() {
        repeat(20) { assertFalse(end.isHeard(50_000, frame = 30_000, age = 20.milliseconds)) }
        assertFalse(end.isHeard(50_000, null, then))
        assertFalse(end.isHeard(50_000, frame = 30_000, age = 20.milliseconds))
        // From here on it is gone for good.
        assertEquals(260.milliseconds, wait { end.isHeard(50_000, null, then) })
    }

    /** The count goes from the largest number to the smallest, here 1000 frames before the end. */
    @Test fun countStartsAgain() {
        val at = Int.MIN_VALUE + 1000
        assertFalse(end.isHeard(at, frame = Int.MAX_VALUE - 2000, age = 99.milliseconds))
        assertFalse(end.isHeard(at, frame = Int.MAX_VALUE - 1400, age = 99.milliseconds))
        assertTrue(end.isHeard(at, frame = Int.MAX_VALUE - 1400, age = 101.milliseconds))
    }

    @Test fun neverWaitsLongerThanTheLimit() {
        assertEquals(2.seconds, wait { end.isHeard(500_000, frame = 0, age = 20.milliseconds) })
    }
}
