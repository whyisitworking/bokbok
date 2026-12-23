package io.github.whyisitworking.kittenoxide

import android.app.Activity
import android.content.BroadcastReceiver
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlin.time.measureTime
import kotlin.time.measureTimedValue

/** Since Android 15, only an app that can be seen gets the audio focus. */
class TestActivity : Activity()

/** The real output, almost silent. */
class PlayerTest {
    private val sentence = "Hello there, this is the kitten."
    private val text = "One more sentence about the kitten and the moon. ".repeat(40)

    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext
    private val audio = context.getSystemService(AudioManager::class.java)
    private val opened = CopyOnWriteArrayList<KittenTts>()
    private val requests = CopyOnWriteArrayList<AudioFocusRequest>()

    /** For every test: the runner closes it at the end of each. */
    @Before fun show() {
        val intent = Intent(context, TestActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        InstrumentationRegistry.getInstrumentation().startActivitySync(intent)
    }

    @After fun cleanUp() {
        opened.forEach { it.close() }
        requests.forEach { audio.abandonAudioFocusRequest(it) }
    }

    @Test fun realPlayer() = test {
        val player = quietPlayer()
        val tts = open(player)
        val (result, took) = measureTimedValue { tts.speak(sentence) }
        Log.i("KittenTest", "$result, took $took")
        assertNull(player.track) // released before it returned
        assertTrue("${result.audio}", result.audio > 1.seconds)
        assertTrue("$took", took >= result.audio)
        assertTrue("$took", took < result.audio + result.firstAudio + 500.milliseconds)
    }

    @Test fun speaksFromTheMainThread() = test {
        val tts = open(quietPlayer())
        withContext(Dispatchers.Main) { assertTrue(tts.speak(sentence).audio > 1.seconds) }
    }

    @Test fun stopIsSilentAtOnce() = test {
        val player = quietPlayer()
        val tts = open(player)
        val speech = speaking(tts, player, text)
        val took = measureTime {
            tts.stop()
            speech.await()
        }
        assertTrue("$took", took < 100.milliseconds)
        assertNull(player.track)
    }

    @Test fun cancelIsSilentAtOnce() = test {
        val player = quietPlayer()
        val speech = speaking(open(player), player, text)
        val took = measureTime {
            speech.cancel()
            speech.join()
        }
        assertTrue("$took", took < 100.milliseconds)
        assertNull(player.track)
        assertThrows<CancellationException> { speech.await() }
    }

    // The audio focus

    @Test fun lostFocusInterrupts() = test {
        for (gain in listOf(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT, AudioManager.AUDIOFOCUS_GAIN)) {
            val player = quietPlayer()
            val speech = speaking(open(player), player, text)
            requestFocus(gain)
            withTimeout(1.seconds) { assertThrows<KittenException.Interrupted> { speech.await() } }
            assertNull(player.track)
        }
    }

    @Test fun lowersTheVolumeForAShortSound() = test {
        val player = quietPlayer()
        val speech = speaking(open(player), player, text)
        assertEquals(1f, player.focus!!.volume)
        val request = requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
        until { player.focus!!.volume == 0.2f }
        audio.abandonAudioFocusRequest(request)
        until { player.focus!!.volume == 1f }
        assertTrue(speech.isActive)
        speech.cancel()
    }

    @Test fun givesTheFocusBack() = test {
        val changes = CopyOnWriteArrayList<Int>()
        requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT, changes)
        open(quietPlayer()).speak(sentence)
        until { changes.size == 2 }
        assertEquals(listOf(AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK, AudioManager.AUDIOFOCUS_GAIN), changes)
    }

    @Test fun canLeaveTheFocusToTheApp() = test {
        val changes = CopyOnWriteArrayList<Int>()
        requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT, changes)
        open(Player(context, managesAudioFocus = false, volume = QUIET)).speak(sentence)
        delay(200.milliseconds)
        assertTrue("$changes", changes.isEmpty())
    }

    @Test fun twoEnginesDoNotDisturbEachOther() = test {
        val (one, two) = quietPlayer() to quietPlayer()
        val first = speaking(open(one), one, text)
        val second = speaking(open(two), two, sentence)
        assertEquals(1f, one.focus!!.volume)
        assertTrue(second.await().audio > 1.seconds)
        assertTrue(first.isActive)
        assertEquals(1f, one.focus!!.volume)

        requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT) // the first one still has it
        withTimeout(1.seconds) { assertThrows<KittenException.Interrupted> { first.await() } }
    }

    // Other trouble

    /** Only the system can send the real message. */
    @Test fun unpluggedHeadphonesInterrupt() = test {
        val receivers = CopyOnWriteArrayList<BroadcastReceiver>()
        val watched = object : ContextWrapper(context) {
            override fun registerReceiver(
                receiver: BroadcastReceiver?, filter: IntentFilter, permission: String?, scheduler: Handler?,
            ): Intent? {
                assertTrue(filter.hasAction(AudioManager.ACTION_AUDIO_BECOMING_NOISY))
                receivers += receiver!!
                return super.registerReceiver(receiver, filter, permission, scheduler)
            }

            override fun unregisterReceiver(receiver: BroadcastReceiver?) {
                receivers -= receiver!!
                super.unregisterReceiver(receiver)
            }
        }
        val player = Player(watched, managesAudioFocus = true, volume = QUIET)
        val speech = speaking(open(player), player, text)
        receivers.single().onReceive(context, Intent(AudioManager.ACTION_AUDIO_BECOMING_NOISY))
        withTimeout(1.seconds) { assertThrows<KittenException.Interrupted> { speech.await() } }
        assertTrue(receivers.isEmpty())
    }

    /** As with a dead output: the track stands still, and nobody says so. */
    @Test fun soundThatStopsInterrupts() = test {
        val player = quietPlayer()
        val speech = speaking(open(player), player, text)
        player.track!!.pause()
        val took = measureTime { assertThrows<KittenException.Interrupted> { speech.await() } }
        assertTrue("$took", took > 900.milliseconds && took < 2.seconds)
    }

    // The player alone, with silent pieces

    @Test fun playsPiecesInARow() = test {
        val playing = playing()
        val times = List(5) {
            playing.enqueue(1.seconds)
            playing.time
        }
        playing.player.finish()
        // The track itself takes half a second more than it has played. The Android 8 emulator plays 8% too slowly.
        for ((time, expected) in (times + playing.time).zip(listOf(0.0, 0.0, 0.5, 1.5, 2.5, 5.0))) {
            assertTrue("$times", time >= expected.seconds && time < expected.seconds * 1.1 + 400.milliseconds)
        }
        assertFalse(playing.interrupted)
    }

    /** Together they do not fill the track, which then does not begin before the end is known. */
    @Test fun waitsForLatePieces() = test {
        val playing = playing()
        repeat(4) { playing.enqueue(50.milliseconds) }
        delay(1500.milliseconds)
        assertFalse(playing.interrupted)
        playing.enqueue(1.seconds)
        delay(2500.milliseconds) // the track runs empty
        assertFalse(playing.interrupted)
        playing.enqueue(50.milliseconds)
        playing.player.finish()
        assertFalse(playing.interrupted)
        assertTrue("${playing.time}", playing.time < 5.seconds)
    }

    @Test fun nothingWaitsAfterStop() = test {
        val playing = playing()
        val filling = async(Dispatchers.Default) { repeat(5) { playing.enqueue(1.seconds) } }
        delay(100.milliseconds)
        playing.player.stop()
        withTimeout(100.milliseconds) {
            filling.await()
            playing.player.finish()
        }
        playing.player.stop()

        val never = quietPlayer()
        never.stop()
        never.start { }
        never.enqueue(FloatArray(10))
        never.finish()
        assertNull(never.track)
    }

    // Helpers

    private fun quietPlayer() = Player(context, managesAudioFocus = true, volume = QUIET)

    private suspend fun open(player: Player): KittenTts =
        KittenTts(KittenTts.open(context, pico()).also { opened += it }.engine) { player }

    /** A speech that can be heard. */
    private suspend fun CoroutineScope.speaking(tts: KittenTts, player: Player, text: String): Deferred<SpeechResult> {
        val speech = async(Dispatchers.Default) { tts.speak(text) }
        until { (player.track?.playbackHeadPosition ?: 0) > 0 }
        return speech
    }

    /** As another app does. */
    private fun requestFocus(gain: Int, changes: MutableList<Int> = mutableListOf()): AudioFocusRequest {
        val request = AudioFocusRequest.Builder(gain)
            .setOnAudioFocusChangeListener({ changes += it }, Handler(Looper.getMainLooper()))
            .build()
        requests += request
        assertEquals(AudioManager.AUDIOFOCUS_REQUEST_GRANTED, audio.requestAudioFocus(request))
        return request
    }

    private suspend fun until(condition: () -> Boolean) = withTimeout(3.seconds) {
        while (!condition()) delay(2.milliseconds)
    }

    /** A player that has started, without a speech. */
    private class Playing(val player: Player) {
        @Volatile var interrupted = false
        private val start = TimeSource.Monotonic.markNow()
        val time get() = start.elapsedNow()

        suspend fun enqueue(length: Duration) =
            player.enqueue(FloatArray((length / 1.seconds * KittenTts.SAMPLE_RATE).toInt()))
    }

    private suspend fun playing() = Playing(quietPlayer()).also {
        it.player.start {
            it.interrupted = true
            it.player.stop()
        }
    }

    private companion object {
        const val QUIET = 0.001f
    }
}
