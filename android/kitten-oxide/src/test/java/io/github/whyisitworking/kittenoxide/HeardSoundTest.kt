package io.github.whyisitworking.kittenoxide

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds

/** 2400 samples are 100 ms. */
class HeardSoundTest {
    private val sound = HeardSound()
    private val start = 7_000_000_000L

    /** What has been heard [at] a time, when the track has played [played] and the output was at [frame] [age] ago. */
    private fun heard(
        at: Duration, played: Long, frame: Int?, age: Duration = Duration.ZERO, head: Int = played.toInt(),
    ): Long {
        val now = start + at.inWholeNanoseconds
        return sound.samples(played, head, frame?.let { PlayedFrame(it, now - age.inWholeNanoseconds) }, now)
    }

    @Test fun goesOnFromTheTimestamp() {
        assertEquals(45_600, heard(1.seconds, played = 50_000, frame = 45_600))
        assertEquals(48_000, heard(1.seconds, played = 50_000, frame = 45_600, age = 100.milliseconds))
        // Some outputs say when a frame is going to be heard.
        assertEquals(43_200, heard(1.seconds, played = 50_000, frame = 45_600, age = (-100).milliseconds))
        // Nothing is heard before the track has played it.
        assertEquals(50_000, heard(1.seconds, played = 50_000, frame = 45_600, age = 500.milliseconds))
    }

    /** At first a frame of 0 may only say that the output has not begun. */
    @Test fun nothingIsHeardBeforeTheOutputBegins() {
        assertEquals(0, heard(1.seconds, played = 4_800, frame = 0, age = 100.milliseconds))
        assertEquals(1_200, heard(1.seconds, played = 4_800, frame = 480, age = 30.milliseconds))
    }

    /** Then the track has nothing to play until the next piece comes, which is heard only after the output's delay. */
    @Test fun pieceAfterAnUnderrun() {
        assertEquals(24_000, heard(1.seconds, played = 24_000, frame = 24_000, age = 50.milliseconds))
        sound.ranDry(24_000)
        // The next piece is on its way to the ear, and the timestamps are still those of the end.
        assertEquals(24_000, heard(1.2.seconds, played = 26_400, frame = 24_000, age = 100.milliseconds))
        assertEquals(23_000, heard(1.2.seconds, played = 26_400, frame = 23_000))
        assertEquals(24_480, heard(1.3.seconds, played = 28_800, frame = 24_240, age = 10.milliseconds))
    }

    /** To a headset with a longer delay: it is heard again, and nothing comes too early. */
    @Test fun changeOfTheOutput() {
        assertEquals(47_600, heard(1.seconds, played = 50_000, frame = 47_600))
        // The head goes on, and the output says nothing for a while.
        assertEquals(46_400, heard(1.1.seconds, played = 52_400, frame = null))
        assertEquals(42_800, heard(1.2.seconds, played = 54_800, frame = 42_800))
        // From here on the longer delay counts, also without a timestamp.
        assertEquals(45_200, heard(1.3.seconds, played = 57_200, frame = null))
    }

    @Test fun withoutTimestamps() {
        // 250 ms behind the track, also if the timestamp is old.
        assertEquals(44_000, heard(1.seconds, played = 50_000, frame = null))
        assertEquals(46_400, heard(1.1.seconds, played = 52_400, frame = 47_600, age = 3.seconds))
        // The track stands still because it has no more, and the rest is heard all the same.
        assertEquals(48_800, heard(1.2.seconds, played = 52_400, frame = null))
        assertEquals(52_400, heard(1.6.seconds, played = 52_400, frame = null))
    }

    /** An output that repeats the same frame for ever must not keep all words back. */
    @Test fun timestampThatStandsStill() {
        assertEquals(0, heard(1.seconds, played = 40_000, frame = 0))
        assertEquals(12_000, heard(2.5.seconds, played = 60_000, frame = 0))
    }

    /** The way that such a timestamp seems to be behind must not count when there is none any more. */
    @Test fun timestampThatStandsStillAndGoes() {
        assertEquals(2_400, heard(1.seconds, played = 24_000, frame = 2_400))
        assertEquals(192_000, heard(10.seconds, played = 240_000, frame = 2_400))
        assertEquals(194_400, heard(10.1.seconds, played = 242_400, frame = null))
    }

    /** After 49 hours, the count goes from the largest number to the smallest. */
    @Test fun countStartsAgain() {
        val played = 4_294_967_296L + 1_000
        sound.ranDry(1)
        assertEquals(played - 2_000, heard(1.seconds, played, frame = -1_000, head = 1_000))
        val half = Int.MAX_VALUE + 1_001L
        assertEquals(half - 3_000, heard(2.seconds, half, frame = Int.MAX_VALUE - 1_999, head = Int.MIN_VALUE + 1_000))
    }

    @Test fun looksExactlyWhenTheWordIsDue() {
        assertEquals(101.milliseconds, sound.pause(2_400, isFirst = true))
        assertEquals(1.milliseconds, sound.pause(0, isFirst = true))
        // It was not there yet, because the sound has stood still.
        assertEquals(101.milliseconds, sound.pause(2_400, isFirst = false))
    }

    /** At most 30 times a second, and often enough to notice a change of the output. */
    @Test fun looksNeitherTooOftenNorTooRarely() {
        for (missing in 0L..200_000L step 7) {
            val pause = sound.pause(missing, isFirst = false)
            assertTrue("$pause", pause >= 34.milliseconds && pause <= 300.milliseconds)
        }
        // The last look is not a moment after the one before, which would put it off.
        var missing = 24_000L + 100
        var late = Duration.ZERO
        while (missing > 0) {
            val pause = sound.pause(missing, isFirst = false)
            missing -= (pause.inWholeMilliseconds * 24)
            late = -(missing / 24).milliseconds
        }
        assertTrue("$late", late <= 1.milliseconds)
    }
}
