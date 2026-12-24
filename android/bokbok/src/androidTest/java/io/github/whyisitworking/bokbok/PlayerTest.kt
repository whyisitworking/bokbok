package io.github.whyisitworking.bokbok

import android.app.Activity
import android.content.BroadcastReceiver
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.Message
import android.os.ParcelFileDescriptor
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.withTimeoutOrNull
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import java.lang.ref.WeakReference
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import kotlin.coroutines.resume
import kotlin.coroutines.suspendCoroutine
import kotlin.random.Random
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
    private val opened = CopyOnWriteArrayList<BokbokTts>()
    private val players = CopyOnWriteArrayList<Player>()
    private val requests = CopyOnWriteArrayList<AudioFocusRequest>()

    /** For every test: the runner closes it at the end of each. */
    @Before fun show() {
        val intent = Intent(context, TestActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        InstrumentationRegistry.getInstrumentation().startActivitySync(intent)
    }

    @After fun cleanUp() {
        opened.forEach { it.close() }
        players.forEach { it.stop() }
        requests.forEach { audio.abandonAudioFocusRequest(it) }
    }

    @Test fun realPlayer() = test {
        val player = quietPlayer()
        val tts = open(player)
        val (result, took) = measureTimedValue { tts.speak(sentence) }
        Log.i("BokbokTest", "$result, took $took")
        assertNull(player.track) // released before it returned
        assertTrue("${result.audio}", result.audio > 1.seconds)
        assertTrue("$took", took >= result.audio)
        assertTrue("$took", took < result.audio + result.firstAudio + 1.5.seconds)
    }

    @Test fun speaksFromTheMainThread() = test {
        val tts = open(quietPlayer())
        withContext(Dispatchers.Main) { assertTrue(tts.speak(sentence).audio > 1.seconds) }
    }

    /** Each about when its time in the speech says, and never before the track has played it. */
    @Test fun wordsComeWhenTheyAreHeard() = test {
        val player = quietPlayer()
        val tts = open(player)
        val words = mutableListOf<SpokenWord>()
        val times = mutableListOf<Duration>()
        val lags = mutableListOf<Duration>()
        val clock = TimeSource.Monotonic.markNow()
        val spoken = "Hello there. This is the kitten, and it has five things to say: one, two, three, four and five."
        tts.speak(spoken) {
            words += it
            times += clock.elapsedNow()
            lags += duration(player.track!!.playbackHeadPosition.toLong()) - it.start
        }
        val late = words.zip(times) { word, time -> (time - times[0]) - (word.start - words[0].start) }
        Log.i("BokbokTest", "words after the track: $lags, later than the first: $late")
        assertEquals(spoken.split(" "), words.map { spoken.substring(it.source) })
        // A busy machine may hold up a single word, but not most of them.
        assertTrue("$lags", lags.all { it >= Duration.ZERO && it < 1.seconds })
        assertTrue("$lags", lags.sorted()[lags.size / 2] < 300.milliseconds)
        // The Android 8 emulator plays 8% too slowly.
        for ((word, delay) in words zip late) {
            assertTrue("$late", delay > (-1).seconds && delay < word.start * 0.1 + 1.seconds)
        }
    }

    /** Too long for one piece: each part is a word of its own, from the same place in the text. */
    @Test fun wordInTwoPieces() = test {
        val tts = open(quietPlayer())
        val long = "kitten".repeat(120)
        val spoken = "Look: $long end."
        val pieces = tts.stream(spoken, speed = 4f).toList()
        val parts = pieces.map { piece -> piece.words.filter { long in spoken.substring(it.source) } }
            .filter { it.isNotEmpty() }
        Log.i("BokbokTest", "one word in ${parts.size} of ${pieces.size} pieces: $parts".replace(long, "…"))
        assertTrue("${parts.size}", parts.size >= 2)
        assertTrue(parts.flatten().zipWithNext().all { (one, next) -> one.end <= next.start && one.start < next.start })

        val heard = mutableListOf<IntRange>()
        tts.speak(spoken, speed = 4f) { heard += it.source }
        assertEquals(pieces.flatMap { it.words }.map { it.source }, heard)
    }

    /** The main thread is busy with a word for longer than what is there of the speech lasts. */
    @Test fun soundGoesOnWhileAWordHoldsTheMainThread() = test {
        val player = quietPlayer()
        val tts = open(player)
        val pieces = tts.stream(text, speed = 4f).toList()
        assertTrue("${pieces.size}", pieces.size >= 4)
        val length = pieces.sumOf { it.samples.size }
        val busy = CountDownLatch(1)
        val speech = async(Dispatchers.Main) { tts.speak(text, speed = 4f) { busy.await() } }
        try {
            withTimeout(60.seconds) {
                while (player.track == null) delay(10.milliseconds)
                var last = 0
                // To the end, after which the player gives everything back. Just before, the track goes back to 0 and
                // then throws.
                while (true) {
                    val track = player.track ?: break
                    last = maxOf(last, runCatching { track.playbackHeadPosition }.getOrDefault(0))
                    delay(5.milliseconds)
                }
                assertTrue("$last of $length", last >= length * 0.95)
            }
            until { AudioFocus.current == null } // right after the track, although `speak` has not returned
        } finally {
            busy.countDown()
        }
        speech.await()
    }

    /** From a call that comes on the main thread, as in an app: no word after it. */
    @Test fun noWordAfterStop() = test {
        val player = quietPlayer()
        val tts = open(player)
        withContext(Dispatchers.Main) {
            var words = 0
            val speech = async { tts.speak(text) { words++ } }
            until { words == 3 }
            tts.stop()
            speech.await()
            delay(500.milliseconds)
            assertEquals(3, words)
        }
    }

    @Test fun exceptionInAWordSilences() = test {
        val player = quietPlayer()
        val tts = open(player)
        assertThrows<IllegalStateException> { tts.speak(text) { error("of the app") } }
        assertNull(player.track)
        assertNull(AudioFocus.current)
    }

    @Test fun stopIsSilentAtOnce() = test {
        val player = quietPlayer()
        val tts = open(player)
        val speech = speaking(tts, player, text)
        val took = measureTime {
            tts.stop()
            speech.await()
        }
        assertTrue("$took", took < 400.milliseconds) // the track has half a second
        assertNull(player.track)
    }

    @Test fun cancelIsSilentAtOnce() = test {
        val player = quietPlayer()
        val speech = speaking(open(player), player, text)
        val took = measureTime {
            speech.cancel()
            speech.join()
        }
        assertTrue("$took", took < 400.milliseconds) // the track has half a second
        assertNull(player.track)
        assertThrows<CancellationException> { speech.await() }
    }

    // The audio focus

    @Test fun lostFocusInterrupts() = test {
        for (gain in listOf(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT, AudioManager.AUDIOFOCUS_GAIN)) {
            val player = quietPlayer()
            val speech = speaking(open(player), player, text)
            requestFocus(gain)
            withTimeout(10.seconds) { assertThrows<BokbokException.Interrupted> { speech.await() } }
            assertNull(player.track)
        }
    }

    @Test fun lowersTheVolumeForAShortSound() = test {
        val player = quietPlayer()
        val speech = speaking(open(player), player, text)
        assertEquals(QUIET, player.trackVolume)
        val request = requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
        until { player.trackVolume == QUIET * 0.2f }
        audio.abandonAudioFocusRequest(request)
        until { player.trackVolume == QUIET }
        assertTrue(speech.isActive)
        speech.cancel()
    }

    @Test fun givesTheFocusBack() = test {
        val changes = CopyOnWriteArrayList<Int>()
        requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT, changes)
        val player = quietPlayer()
        val speech = speaking(open(player), player, sentence)
        assertNotNull(AudioFocus.current)
        speech.await()
        assertNull(AudioFocus.current) // already, and not a little later
        until { changes.size == 2 }
        assertEquals(listOf(AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK, AudioManager.AUDIOFOCUS_GAIN), changes)
    }

    @Test fun canLeaveTheFocusToTheApp() = test {
        val changes = CopyOnWriteArrayList<Int>()
        requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT, changes)
        val watched = Watched(context)
        val player = Player(watched, managesAudioFocus = false, volume = QUIET)
        val tts = open(player)
        val speech = speaking(tts, player, sentence)
        assertTrue(watched.receivers.isEmpty()) // unplugged headphones are the app's business too
        tts.pause()
        assertTrue(tts.resume())
        assertTrue(watched.receivers.isEmpty())
        speech.await()
        delay(200.milliseconds)
        assertTrue("$changes", changes.isEmpty())
    }

    @Test fun twoEnginesDoNotDisturbEachOther() = test {
        val (one, two) = quietPlayer() to quietPlayer()
        val first = speaking(open(one), one, text)
        val second = speaking(open(two), two, sentence)
        assertEquals(QUIET, one.trackVolume)
        assertTrue(second.await().audio > 1.seconds)
        assertTrue(first.isActive)
        assertEquals(QUIET, one.trackVolume)

        requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT) // the first one still has it
        withTimeout(10.seconds) { assertThrows<BokbokException.Interrupted> { first.await() } }
    }

    /** The app may be busy, and the sound must end all the same. */
    @Test fun lostFocusInterruptsWhileTheMainThreadIsBusy() = test {
        val player = quietPlayer()
        val speech = speaking(open(player), player, text)
        val busy = CountDownLatch(1)
        Handler(Looper.getMainLooper()).post { busy.await() }
        try {
            requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
            withTimeout(10.seconds) { assertThrows<BokbokException.Interrupted> { speech.await() } }
        } finally {
            busy.countDown()
        }
    }

    @Test fun leavesNoThreadBehind() = test {
        val tts = open(quietPlayer())
        tts.speak(sentence)
        tts.close()
        opened.forEach { it.close() }
        until { Thread.getAllStackTraces().keys.none { it.name.startsWith("bokbok") } }
    }

    // Pausing

    /** For longer than any sound may stand still. */
    @Test fun pausesAndGoesOn() = test {
        val changes = CopyOnWriteArrayList<Int>()
        requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT, changes)
        val player = quietPlayer()
        val tts = open(player)
        val spoken = "Hello there. This is the kitten, and it has five things to say: one, two, three, four and five."
        val words = CopyOnWriteArrayList<String>()
        val clock = TimeSource.Monotonic.markNow()
        val speech = async(Dispatchers.Default) { tts.speak(spoken) { words += spoken.substring(it.source) } }
        until { words.size == 5 }

        val took = measureTime {
            tts.pause()
            until { player.track == null }
        }
        assertTrue("$took", took < 200.milliseconds)
        until { AudioFocus.current == null }
        until { changes.size == 2 } // the other app is loud again
        delay(100.milliseconds)
        val before = words.toList()
        delay(8.seconds)
        assertEquals(before, words)
        assertEquals(SpeechState.PAUSED, tts.state.value)
        assertTrue(speech.isActive)

        assertTrue(tts.resume())
        assertEquals(SpeechState.SPEAKING, tts.state.value)
        assertNotNull(AudioFocus.current)
        val result = speech.await()
        val took2 = clock.elapsedNow()
        assertEquals(spoken.split(" "), words)
        assertTrue("$took2", took2 > result.audio + 8.seconds)
        assertTrue("$took2 for ${result.audio}", took2 < result.audio * 1.1 + 8.seconds + 3.seconds)
        assertNull(AudioFocus.current)
    }

    @Test fun pauseBeforeTheFirstPiece() = test {
        val player = quietPlayer()
        val tts = open(player)
        val speech = async(Dispatchers.Default, CoroutineStart.UNDISPATCHED) { tts.speak(sentence) }
        tts.pause()
        delay(3.seconds) // by now, it has been computed
        assertNull(player.track)
        assertNull(AudioFocus.current)
        assertTrue(speech.isActive)
        assertTrue(tts.resume())
        val (result, took) = measureTimedValue { speech.await() }
        assertTrue("$took for ${result.audio}", took > result.audio - 100.milliseconds)
    }

    /** As when a call begins while the first piece is computed. */
    @Test fun refusedResumeBeforeTheFirstPiece() = test {
        val player = quietPlayer()
        val model = HeldModel()
        val tts = open(player, model)
        val speech = async(Dispatchers.Default, CoroutineStart.UNDISPATCHED) { tts.speak(sentence) }
        tts.pause()
        refusingFocus {
            assertFalse(tts.resume())
            assertEquals(SpeechState.PAUSED, tts.state.value)
            model.release()
            delay(500.milliseconds)
            assertTrue(speech.isActive)
            assertNull(player.track)
            assertFalse(tts.resume())
        }
        assertTrue(tts.resume())
        assertEquals(1.seconds, speech.await().audio)
        assertNull(AudioFocus.current)
    }

    @Test fun resumeBeforeTheFirstPieceKeepsTheFocus() = test {
        val watched = Watched(context)
        val player = Player(watched, managesAudioFocus = true, volume = QUIET).also { players += it }
        val model = HeldModel()
        val tts = open(player, model)
        val speech = async(Dispatchers.Default, CoroutineStart.UNDISPATCHED) { tts.speak(sentence) }
        repeat(2) {
            tts.pause()
            until { AudioFocus.current == null && watched.receivers.isEmpty() }
            assertTrue(tts.resume())
            assertNotNull(AudioFocus.current)
            assertEquals(1, watched.receivers.size)
            assertNull(player.track)
        }
        val focus = AudioFocus.current
        model.release()
        until { player.track != null }
        assertTrue(focus === AudioFocus.current)
        assertEquals(1, watched.receivers.size)
        assertEquals(1.seconds, speech.await().audio)
        assertNull(AudioFocus.current)
        assertTrue(watched.receivers.isEmpty())
    }

    @Test fun givesTheFocusBackIfThereIsNoFirstPiece() = test {
        for (end in listOf<(BokbokTts, Deferred<SpeechResult>, HeldModel) -> Unit>(
            { tts, _, _ -> tts.stop() }, { _, speech, _ -> speech.cancel() }, { tts, _, _ -> tts.close() },
            { _, _, model -> model.fail() },
        )) {
            for (holdsStart in listOf(true, false)) {
                val model = HeldModel(holdsStart)
                val tts = open(quietPlayer(), model)
                val speech = async(Dispatchers.Default, CoroutineStart.UNDISPATCHED) { tts.speak(sentence) }
                tts.pause()
                assertTrue(tts.resume())
                assertNotNull(AudioFocus.current)
                end(tts, speech, model)
                speech.join()
                assertNull(AudioFocus.current) // already
                model.release()
            }
        }
        until { Thread.getAllStackTraces().keys.none { it.name == "bokbok-player" } }
    }

    @Test fun interruptionBeforeTheFirstPiece() = test {
        for (interrupt in listOf<(Watched) -> Unit>(
            { requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT) }, { it.unplug() },
        )) {
            for (behaviour in InterruptionBehavior.entries) {
                val watched = Watched(context)
                val player = Player(watched, managesAudioFocus = true, volume = QUIET).also { players += it }
                val model = HeldModel()
                val tts = open(player, model, behaviour)
                val speech = async(Dispatchers.Default, CoroutineStart.UNDISPATCHED) { tts.speak(sentence) }
                tts.pause()
                assertTrue(tts.resume())
                interrupt(watched)
                if (behaviour == InterruptionBehavior.STOP) {
                    // At once, although the model still computes.
                    withTimeout(5.seconds) { assertThrows<BokbokException.Interrupted> { speech.await() } }
                    model.release()
                } else {
                    until { tts.state.value == SpeechState.PAUSED }
                    model.release()
                    delay(300.milliseconds)
                    assertNull(player.track)
                    assertTrue(tts.resume())
                    assertEquals(1.seconds, speech.await().audio)
                }
                assertNull(AudioFocus.current)
            }
        }
    }

    /** Between the birth of the thread and the first work on it. A second track would play for ever. */
    @Test fun pauseAndResumeInTheMiddleOfTheStart() = test {
        val watched = Watched(context)
        lateinit var player: Player
        var isFirst = true
        player = Player(watched, managesAudioFocus = true, volume = QUIET) { looper ->
            object : Handler(looper) {
                override fun sendMessageAtTime(message: Message, time: Long): Boolean {
                    if (isFirst) {
                        isFirst = false
                        player.pause()
                        player.resume { }
                    }
                    return super.sendMessageAtTime(message, time)
                }
            }
        }.also { players += it }
        assertEquals(1.seconds, open(player, HeldModel().also { it.release() }).speak(sentence).audio)
        assertEquals(1, watched.registrations)
        assertTrue(watched.receivers.isEmpty())
    }

    /** At any place, also in the silence after the last word: nothing is lost, and little is heard twice. */
    @Test fun manyPauses() = test {
        val playing = playing()
        playing.enqueue(2.seconds)
        val finishing = async(Dispatchers.Default) { playing.player.finish() }
        var heard = Duration.ZERO
        var pauses = 0
        while (!finishing.isCompleted) {
            assertTrue(playing.resume())
            val from = TimeSource.Monotonic.markNow()
            delay(300.milliseconds)
            playing.player.pause()
            heard += from.elapsedNow()
            pauses++
            delay(20.milliseconds)
            assertNull(playing.player.track)
            assertTrue("$pauses pauses", pauses < 60)
        }
        Log.i("BokbokTest", "2 s with $pauses pauses took $heard")
        assertTrue("$heard", heard > 1.9.seconds)
        assertFalse(playing.interrupted)
    }

    /** The first sample that is heard after a pause. */
    @Test fun goesOnWhereItStopped() = test {
        val playing = playing()
        playing.enqueue(5.seconds)
        until { playing.player.track!!.playbackHeadPosition > BokbokTts.SAMPLE_RATE }
        val head = playing.player.track!!.playbackHeadPosition
        playing.player.pause()
        until { playing.player.track == null }
        // All before a fifth of a second is known to have been heard, and nothing after the sound that was played.
        assertTrue(playing.resume())
        withTimeout(400.milliseconds) { playing.player.waitUntilHeard(head - BokbokTts.SAMPLE_RATE / 5L - 1) }
        val later = async(Dispatchers.Default) { playing.player.waitUntilHeard(head + BokbokTts.SAMPLE_RATE / 2L) }
        delay(200.milliseconds)
        assertTrue(later.isActive)
        later.await()
        playing.player.stop()
    }

    @Test fun unpluggedHeadphonesPause() = test {
        val watched = Watched(context)
        val player = Player(watched, managesAudioFocus = true, volume = QUIET).also { players += it }
        val tts = open(player, InterruptionBehavior.PAUSE)
        val speech = speaking(tts, player, sentence)
        watched.unplug()
        until { tts.state.value == SpeechState.PAUSED && player.track == null }
        assertTrue(watched.receivers.isEmpty()) // while paused, it does not matter
        assertTrue(tts.resume())
        assertEquals(1, watched.receivers.size)
        assertTrue(speech.await().audio > 1.seconds)
        assertTrue(watched.receivers.isEmpty())
    }

    @Test fun lostFocusPauses() = test {
        val player = quietPlayer()
        val tts = open(player, InterruptionBehavior.PAUSE)
        val speech = speaking(tts, player, sentence)
        val changes = CopyOnWriteArrayList<Int>()
        requestFocus(AudioManager.AUDIOFOCUS_GAIN, changes)
        until { tts.state.value == SpeechState.PAUSED && player.track == null }
        assertNull(AudioFocus.current)
        // Again, while it is paused: nobody is told, and nothing changes.
        requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
        delay(500.milliseconds)
        assertEquals(SpeechState.PAUSED, tts.state.value)
        assertTrue(speech.isActive)
        assertTrue(tts.resume())
        assertTrue(speech.await().audio > 1.seconds)
    }

    @Test fun lostFocusWhilePausedDoesNotStop() = test {
        val player = quietPlayer()
        val tts = open(player)
        val speech = speaking(tts, player, sentence)
        tts.pause()
        until { AudioFocus.current == null }
        requestFocus(AudioManager.AUDIOFOCUS_GAIN)
        delay(500.milliseconds)
        assertTrue(speech.isActive)
        assertTrue(tts.resume())
        assertTrue(speech.await().audio > 1.seconds)
    }

    /** As with a dead output, which a new track repairs. */
    @Test fun soundThatStopsPauses() = test {
        val player = quietPlayer()
        val tts = open(player, InterruptionBehavior.PAUSE)
        val speech = speaking(tts, player, sentence)
        player.track!!.pause()
        until { tts.state.value == SpeechState.PAUSED }
        assertTrue(tts.resume())
        assertTrue(speech.await().audio > 1.seconds)
    }

    /** Nothing repairs an output of which the new track fails too. But one that has played in between has worked. */
    @Test fun soundThatStopsAgain() = test {
        val player = quietPlayer()
        val tts = open(player, InterruptionBehavior.PAUSE)
        val speech = speaking(tts, player, text)
        repeat(2) {
            until { player.track!!.playbackHeadPosition > BokbokTts.SAMPLE_RATE }
            player.track!!.pause()
            until { tts.state.value == SpeechState.PAUSED }
            assertTrue(tts.resume())
        }
        player.track!!.pause()
        withTimeout(20.seconds) { assertThrows<BokbokException.AudioOutput> { speech.await() } }
        assertEquals(SpeechState.IDLE, tts.state.value)
        assertNull(player.track)
        assertNull(AudioFocus.current)
    }

    @Test fun pausedSpeechEndsAtOnce() = test {
        for (end in listOf<(BokbokTts, Deferred<SpeechResult>) -> Unit>(
            { tts, _ -> tts.stop() }, { _, speech -> speech.cancel() }, { tts, _ -> tts.close() },
        )) {
            val player = quietPlayer()
            val tts = open(player)
            val speech = speaking(tts, player, text)
            tts.pause()
            delay(100.milliseconds)
            val took = measureTime {
                end(tts, speech)
                speech.join()
            }
            assertTrue("$took", took < 200.milliseconds)
            assertFalse(tts.resume())
            assertNull(player.track)
            assertNull(AudioFocus.current)
        }
    }

    /** The volume of a new track, and that of the focus. */
    @Test fun lowersTheVolumeAfterAPauseToo() = test {
        val player = quietPlayer()
        val tts = open(player)
        val speech = speaking(tts, player, text)
        tts.pause()
        assertTrue(tts.resume())
        assertEquals(QUIET, player.trackVolume)
        requestFocus(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
        until { player.trackVolume == QUIET * 0.2f }
        assertTrue(speech.isActive)
        speech.cancel()
    }

    @Test fun randomPauses() = test {
        for (seed in 0..<12) {
            val random = Random(seed)
            val player = quietPlayer()
            val tts = open(player)
            val words = CopyOnWriteArrayList<IntRange>()
            val speech = async(Dispatchers.Default) { tts.speak(sentence, speed = 4f) { words += it.source } }
            withTimeout(60.seconds) {
                repeat(25) {
                    delay(random.nextInt(60).milliseconds)
                    if (random.nextBoolean()) tts.pause() else launch(Dispatchers.Default) { tts.resume() }
                }
                while (!speech.isCompleted) {
                    tts.resume()
                    delay(10.milliseconds)
                }
            }
            speech.await()
            assertEquals(Regex("\\S+").findAll(sentence).map { it.range }.toList(), words)
            assertNull(player.track)
            tts.close()
        }
    }

    // Other trouble

    /** Only the system can send the real message. */
    @Test fun unpluggedHeadphonesInterrupt() = test {
        val watched = Watched(context)
        val player = Player(watched, managesAudioFocus = true, volume = QUIET)
        val speech = speaking(open(player), player, text)
        watched.unplug()
        withTimeout(10.seconds) { assertThrows<BokbokException.Interrupted> { speech.await() } }
        assertTrue(watched.receivers.isEmpty())
    }

    /** As with a dead output: the track stands still, and nobody says so. */
    @Test fun soundThatStopsInterrupts() = test {
        val player = quietPlayer()
        val speech = speaking(open(player), player, text)
        until { player.track!!.playbackHeadPosition > BokbokTts.SAMPLE_RATE / 2 } // it has more patience at first
        player.track!!.pause()
        val took = measureTime { assertThrows<BokbokException.Interrupted> { speech.await() } }
        assertTrue("$took", took > 2.4.seconds && took < 4.8.seconds)
    }

    /** A headset may take some seconds to begin. */
    @Test fun waitsLongerForTheBeginning() = test {
        val playing = playing()
        val track = playing.player.track!!
        track.pause()
        playing.enqueue(1.seconds)
        delay(4.seconds)
        assertFalse(playing.interrupted)
        assertTrue(track.playbackHeadPosition < 0.1 * BokbokTts.SAMPLE_RATE) // it takes a little even so
        withTimeout(20.seconds) { while (!playing.interrupted) delay(10.milliseconds) }
    }

    // The player alone, with silent pieces

    @Test fun playsPiecesInARow() = test {
        val playing = playing()
        val times = List(5) {
            playing.enqueue(1.seconds)
            playing.time
        }
        playing.player.finish()
        val end = playing.time
        assertTrue("$end", end >= 5.seconds)
        // The third has to wait until the first has been played. The output takes some sound ahead of time, and the
        // Android 8 emulator plays 8% too slowly.
        for ((time, expected) in (times + end).zip(listOf(0.0, 0.0, 1.0, 2.0, 3.0, 5.0))) {
            assertTrue("$times", time > expected.seconds - 100.milliseconds)
            assertTrue("$times, $end", time < expected.seconds * 1.1 + 800.milliseconds)
        }
        assertFalse(playing.interrupted)
    }

    /** The track would have room for all of them. */
    @Test fun shortPiecesAreNotTakenAheadOfTime() = test {
        assumeTrue(Build.VERSION.SDK_INT >= 31) // before, a track does not begin until it is full
        val playing = playing()
        repeat(3) { playing.enqueue(150.milliseconds) }
        assertTrue("${playing.time}", playing.time > 50.milliseconds)
        playing.enqueue(150.milliseconds)
        assertTrue("${playing.time}", playing.time > 200.milliseconds)
        playing.player.finish()
        assertFalse(playing.interrupted)
    }

    @Test fun shortFirstPieceIsHeardAtOnce() = test {
        assumeTrue(Build.VERSION.SDK_INT >= 31)
        val playing = playing()
        playing.enqueue(200.milliseconds)
        withTimeout(10.seconds) { while (playing.player.track!!.playbackHeadPosition == 0) delay(5.milliseconds) }
        playing.player.stop()
    }

    /** Together they do not fill the track, which before Android 12 does not begin until it is full. */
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
        assertTrue("${playing.time}", playing.time < 8.seconds)
    }

    /** The next piece comes a second late, and so does what is heard in it. */
    @Test fun samplesAfterAnUnderrun() = test {
        val playing = playing()
        playing.enqueue(1.seconds)
        playing.player.waitUntilHeard(0)
        val first = playing.time
        val second = async(Dispatchers.Default) {
            playing.player.waitUntilHeard(BokbokTts.SAMPLE_RATE + 2_400L)
            playing.time
        }
        delay(2.seconds)
        assertTrue(second.isActive)
        val enqueued = playing.time
        playing.enqueue(1.seconds)
        val waited = second.await() - enqueued
        Log.i("BokbokTest", "first sample after $first, the one after the pause $waited after its piece")
        assertTrue("$waited", waited > 95.milliseconds && waited < 950.milliseconds)
        // Also those that never come: the end of the sound ends the waiting.
        val never = async(Dispatchers.Default) { playing.player.waitUntilHeard(Long.MAX_VALUE) }
        playing.player.finish()
        withTimeout(5.seconds) { never.await() }
        playing.player.waitUntilHeard(Long.MAX_VALUE)
    }

    @Test fun nothingWaitsAfterStop() = test {
        val playing = playing()
        val filling = async(Dispatchers.Default) { repeat(5) { playing.enqueue(1.seconds) } }
        val listening = async(Dispatchers.Default) { playing.player.waitUntilHeard(100_000) }
        delay(100.milliseconds)
        playing.player.stop()
        withTimeout(2.seconds) {
            filling.await()
            listening.await()
            playing.player.finish()
        }
        playing.player.stop()

        val never = quietPlayer()
        never.stop()
        never.start()
        never.enqueue(FloatArray(10))
        never.waitUntilHeard(5)
        never.finish()
        assertNull(never.track)
    }

    /** Whoever keeps a speech must not keep its sound: a piece can have 2 MB. */
    @Test fun keepsNoSamplesAfterStop() = test {
        val playing = playing()
        val piece = enqueueUnseen(playing.player)
        playing.player.stop()
        playing.player.finish()
        until {
            Runtime.getRuntime().gc()
            piece.get() == null
        }
        assertNull(playing.player.track)
    }

    /** In a function of its own, so that the test has no reference left. The track takes half a second of it. */
    private suspend fun enqueueUnseen(player: Player): WeakReference<FloatArray> {
        val piece = FloatArray(20 * BokbokTts.SAMPLE_RATE)
        player.enqueue(piece)
        return WeakReference(piece)
    }

    /**
     * With the message queue of Android 17, `post` can return true for work that never runs, if the looper quits at
     * that moment.
     */
    @Test fun nothingWaitsForWorkThatIsLost() = test {
        for (call in listOf<suspend Player.() -> Unit>(
            { enqueue(FloatArray(10)) }, { waitUntilHeard(5) }, { finish() },
            { suspendCoroutine { call -> resume { call.resume(Unit) } } },
        )) {
            var losesWork = false
            val player = Player(context, managesAudioFocus = true, volume = QUIET) { looper ->
                object : Handler(looper) {
                    override fun sendMessageAtTime(message: Message, time: Long) =
                        losesWork || super.sendMessageAtTime(message, time)
                }
            }.also { players += it }
            player.start()
            losesWork = true
            // Not in the scope of the test, which would wait for ever too.
            val waiting = CoroutineScope(Dispatchers.Default).async { player.call() }
            delay(100.milliseconds)
            assertTrue(waiting.isActive)
            player.stop()
            val isDone = withTimeoutOrNull(5.seconds) { waiting.await() } != null
            assertTrue(isDone)
        }
    }

    // Helpers

    private fun quietPlayer() = Player(context, managesAudioFocus = true, volume = QUIET).also { players += it }

    private suspend fun open(
        player: Player, interruptions: InterruptionBehavior = InterruptionBehavior.STOP,
    ): BokbokTts = BokbokTts(BokbokTts.open(context, pico()).also { opened += it }.engine, interruptions) { player }

    private fun open(
        player: Player, model: SpeechModel, interruptions: InterruptionBehavior = InterruptionBehavior.STOP,
    ): BokbokTts {
        val engine = Engine(model, listOf("one"), null, Executors.newSingleThreadExecutor())
        return BokbokTts(engine, interruptions) { player }.also { opened += it }
    }

    /**
     * What the system does during a call, and to an app that cannot be seen. Skips the test where the shell may not
     * change this, as on a OnePlus.
     */
    private suspend fun refusingFocus(body: suspend () -> Unit) {
        fun appops(command: String) = InstrumentationRegistry.getInstrumentation().uiAutomation
            .executeShellCommand("cmd appops $command")
            .let { ParcelFileDescriptor.AutoCloseInputStream(it).use { output -> output.readBytes() } }.decodeToString()
        val focus = "${context.packageName} TAKE_AUDIO_FOCUS"
        appops("set $focus ignore")
        try {
            assumeTrue("the shell may not refuse the focus", "ignore" in appops("get $focus"))
            body()
        } finally {
            appops("set $focus allow")
        }
    }

    /** One second of silence, which it computes until [release]. */
    private class HeldModel(private val holdsStart: Boolean = false) : SpeechModel {
        private val released = CountDownLatch(1)
        @Volatile private var fails = false
        private var isRead = false
        override val accelerator get() = Accelerator.CPU

        fun release() = released.countDown()

        fun fail() {
            fails = true
            release()
        }

        private fun compute() {
            released.await()
            if (fails) throw BokbokException.Engine("a test")
        }

        override fun start(text: String, voice: String?, speed: Float) {
            if (holdsStart) compute()
        }

        override fun next(): SpeechPiece? {
            if (isRead) return null
            compute()
            isRead = true
            return SpeechPiece(FloatArray(BokbokTts.SAMPLE_RATE), emptyList())
        }

        override fun free() = Unit
    }

    /** A speech that can be heard. */
    private suspend fun CoroutineScope.speaking(tts: BokbokTts, player: Player, text: String): Deferred<SpeechResult> {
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

    private suspend fun until(condition: () -> Boolean) = withTimeout(20.seconds) {
        while (!condition()) delay(2.milliseconds)
    }

    /** Knows who wants to be told of unplugged headphones. */
    private class Watched(context: Context) : ContextWrapper(context) {
        val receivers = CopyOnWriteArrayList<BroadcastReceiver>()
        @Volatile var registrations = 0

        fun unplug() = receivers.single().onReceive(this, Intent(AudioManager.ACTION_AUDIO_BECOMING_NOISY))

        override fun registerReceiver(
            receiver: BroadcastReceiver?, filter: IntentFilter, permission: String?, scheduler: Handler?,
        ): Intent? {
            assertTrue(filter.hasAction(AudioManager.ACTION_AUDIO_BECOMING_NOISY))
            receivers += receiver!!
            registrations++
            return super.registerReceiver(receiver, filter, permission, scheduler)
        }

        override fun unregisterReceiver(receiver: BroadcastReceiver?) {
            receivers -= receiver!!
            super.unregisterReceiver(receiver)
        }
    }

    /** A player that has started, without a speech. */
    private class Playing(val player: Player) {
        @Volatile var interrupted = false
        private val start = TimeSource.Monotonic.markNow()
        val time get() = start.elapsedNow()

        suspend fun enqueue(length: Duration) =
            player.enqueue(FloatArray((length / 1.seconds * BokbokTts.SAMPLE_RATE).toInt()))

        suspend fun resume(): Boolean = suspendCoroutine { call -> player.resume { call.resumeWith(it) } }
    }

    private suspend fun playing() = Playing(quietPlayer()).also {
        it.player.onInterruption = { _ ->
            it.interrupted = true
            it.player.stop()
        }
        it.player.start()
    }

    private companion object {
        const val QUIET = 0.001f
    }
}
