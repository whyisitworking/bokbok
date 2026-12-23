package io.github.whyisitworking.kittenoxide

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds

class EndOfSoundTest {
    /** The time of the timestamps, which count from anywhere. */
    private val then = 7_000_000_000L

    /** Whether a speech that ends at the frame [end] has been heard, [age] after the output was at [frame]. */
    private fun heard(
        end: Int, frame: Int, age: Duration, previous: Int? = null, waited: Duration = Duration.ZERO,
    ) = hasBeenHeard(
        end, PlayedFrame(frame, then), previous, now = then + age.inWholeNanoseconds, waited,
    )

    @Test fun goesOnFromTheTimestamp() {
        // 2400 frames are 100 ms.
        assertFalse(heard(end = 50_000, frame = 47_600, age = 99.milliseconds))
        assertTrue(heard(end = 50_000, frame = 47_600, age = 100.milliseconds))
        assertTrue(heard(end = 50_000, frame = 50_000, age = Duration.ZERO))
        // Some outputs say when a frame is going to be heard.
        assertFalse(heard(end = 50_000, frame = 50_100, age = (-10).milliseconds))
    }

    /** A headset that is half a second behind: the short wait without a timestamp does not count. */
    @Test fun waitsForASlowOutput() {
        assertFalse(heard(end = 50_000, frame = 38_000, age = 20.milliseconds, waited = 400.milliseconds))
        assertTrue(heard(end = 50_000, frame = 49_800, age = 20.milliseconds, waited = 500.milliseconds))
    }

    @Test fun missingTimestamp() {
        assertFalse(hasBeenHeard(50_000, null, null, then, waited = 200.milliseconds))
        assertTrue(hasBeenHeard(50_000, null, null, then, waited = 250.milliseconds))
    }

    @Test fun staleTimestamp() {
        // Would have reached the end long ago.
        assertFalse(heard(end = 50_000, frame = 47_600, age = 3.seconds))
        assertTrue(heard(end = 50_000, frame = 47_600, age = 3.seconds, waited = 250.milliseconds))
    }

    @Test fun timestampGoesBackwards() {
        assertFalse(heard(end = 50_000, frame = 49_990, age = 20.milliseconds, previous = 49_995))
        assertTrue(heard(end = 50_000, frame = 49_990, age = 20.milliseconds, previous = 49_990))
    }

    /** The count goes from the largest number to the smallest, here 1000 frames before the end. */
    @Test fun countStartsAgain() {
        val end = Int.MIN_VALUE + 1000
        assertFalse(heard(end, frame = Int.MAX_VALUE - 1400, age = 99.milliseconds))
        assertTrue(heard(end, frame = Int.MAX_VALUE - 1400, age = 101.milliseconds, previous = Int.MAX_VALUE - 2000))
        assertFalse(heard(end, frame = Int.MAX_VALUE - 1400, age = 20.milliseconds))
    }

    @Test fun neverWaitsLongerThanTheLimit() {
        assertFalse(heard(end = 500_000, frame = 0, age = 20.milliseconds, waited = 1980.milliseconds))
        assertTrue(heard(end = 500_000, frame = 0, age = 20.milliseconds, waited = 2.seconds))
    }
}
