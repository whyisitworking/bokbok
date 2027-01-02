package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.play.Cause
import io.github.whyisitworking.bokbok.app.play.Phase
import io.github.whyisitworking.bokbok.app.play.StoredSpeechPlayer
import io.github.whyisitworking.bokbok.app.voice.DEFAULT_VOICE
import io.github.whyisitworking.bokbok.app.voice.EngineFault
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import kotlin.math.abs
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class SpeechPlayerTest {
    @get:Rule val folder = TemporaryFolder()
    private val eleanor = Voice(Model.PICO, "eleanor", "Eleanor")
    private fun sentences(count: Int) = (1..count).joinToString(" ") { "Sentence number $it." }

    private inner class Setup(test: TestScope, val text: String) {
        val engines = FakeEngines(text)
        val output = FakeOutput { test.testScheduler.currentTime }
        val rights = FakeRights()
        val player = StoredSpeechPlayer(
            test.backgroundScope, StandardTestDispatcher(test.testScheduler), engines, output, rights, folder.newFolder(),
        ).apply { open(text, DEFAULT_VOICE, 1f) }
        val state get() = player.state.value
        fun start(sentence: Int) = player.sentences.value[sentence].first
        /** The places in the text that were given to the loudspeaker since the last flush. */
        val places get() = output.written.filter { it != 0.toShort() }.distinct().map { it.toInt() }
    }
    private fun TestScope.pass(millis: Long) { advanceTimeBy(millis); runCurrent() }
    private fun check(text: String, body: suspend TestScope.(Setup) -> Unit) = runTest { Setup(this, text).also { runCurrent(); body(it) } }

    @Test fun `plays everything once, in order, and says how fast it was`() = check("One two. Three. Four five six.") { s ->
        assertEquals(Phase.READY, s.state.phase)
        s.player.play(); pass(2_000)
        assertEquals(Phase.FINISHED, s.state.phase)
        assertEquals(s.text.indices.filter { it > 0 && !s.text[it].isWhitespace() }, s.places)
        assertEquals(300.0, s.state.madeIn!!.speech.inWholeMilliseconds.toDouble(), 5.0)
        assertEquals(1f, s.state.fraction)
        assertEquals(s.text.length, s.state.spokenUntil)
        assertFalse(s.rights.isHeld)
        s.player.play(); pass(50)
        assertTrue(s.state.phase.isRunning); assertEquals(0, s.state.sentence) // again from the beginning
    }

    @Test fun `a jump into a part that is not made starts there, with the right words`() = check(sentences(1000)) { s ->
        s.engines.millisPerPiece = 50
        s.player.play(); pass(300)
        s.player.jumpTo(700); pass(300)
        assertEquals(s.start(700), s.output.firstPlace)
        assertTrue(s.engines.requests.last().first.startsWith("Sentence number 701."))
        val place = s.start(700) + (s.output.heard / 240).toInt()
        val word = s.state.word!!
        assertTrue("$place $word", word.first <= place && place - word.last <= 5)
    }

    @Test fun `going back is instant`() = check(sentences(100)) { s ->
        s.player.play(); pass(3_000)
        val requests = s.engines.requests.size
        s.player.jumpTo(0); pass(50)
        assertTrue(s.output.firstPlace <= 1)
        assertEquals(requests, s.engines.requests.size)
        assertEquals(Phase.PLAYING, s.state.phase)
    }

    @Test fun `ten seconds are ten seconds where the sound is there`() = check(sentences(300)) { s ->
        s.player.play(); pass(15_000)
        val before = s.state.played
        s.player.jumpBy(-10); pass(40)
        assertEquals(10.0, (before - s.state.played).inWholeMilliseconds / 1000.0, 0.2)
    }

    @Test fun `a new voice goes on from the start of the sentence`() = check(sentences(300)) { s ->
        s.player.play(); pass(1_000)
        val sentence = s.state.sentence
        s.player.setVoice(eleanor); pass(100)
        assertEquals(eleanor, s.engines.requests.last().second)
        assertEquals(s.start(sentence), s.output.firstPlace)
        assertTrue(s.state.phase.isRunning)
        s.player.setSpeed(1.5f); pass(100)
        assertEquals(1.5f, s.engines.requests.last().third)
    }

    @Test fun `a new voice after the end starts from the beginning`() = check(sentences(3)) { s ->
        s.player.play(); pass(5_000)
        s.player.setVoice(eleanor); pass(50)
        s.player.play(); pass(100)
        assertEquals(0, s.state.sentence)
        assertTrue(s.output.firstPlace <= 1)
    }

    @Test fun `forward in an unfinished last sentence does not start it again`() =
        check("This sentence about version 1.5 is the only one.") { s ->
            s.engines.millisPerPiece = 2_000 // the engine of the test cuts at the point of 1.5
            s.player.play(); pass(2_200)
            s.player.jumpBy(10); pass(2_000)
            assertTrue(s.output.firstPlace > s.text.indexOf('.'))
        }

    @Test fun `makes only a little more than is needed`() = check(sentences(2000)) { s ->
        s.player.play(); pass(1_000)
        assertTrue("${s.engines.pieces}", s.engines.pieces in 100..300) // 45 seconds are about 210 of them
        s.player.pause(); pass(60_000)
        assertTrue(s.engines.pieces <= 300)
        assertEquals(1, s.engines.requests.size)
    }

    @Test fun `many quick taps end at the last place`() = check(sentences(1000)) { s ->
        s.engines.millisPerPiece = 50
        s.player.play(); pass(500)
        val before = s.places.last()
        repeat(8) { s.player.jumpBy(10); pass(20) }
        pass(400)
        assertEquals(Phase.PLAYING, s.state.phase)
        assertEquals(s.places.sorted(), s.places)
        assertTrue(s.places.first() > before + 100)
    }

    @Test fun `a transcript without punctuation can be jumped in`() = check("and then we went on ".repeat(300)) { s ->
        s.player.play(); pass(200)
        s.player.jumpTo(5); pass(100)
        assertTrue(abs(s.output.firstPlace - s.start(5)) <= 1)
    }

    @Test fun `a text with nothing to say does not hang`() = check("*** 🙂.") { s ->
        s.player.play(); pass(500)
        assertEquals(Phase.READY, s.state.phase)
        assertFalse(s.rights.isHeld)
    }

    @Test fun `a call pauses, and only the person goes on`() = check(sentences(100)) { s ->
        s.player.play(); pass(1_000)
        s.rights.onLost(Cause.CALL); pass(20)
        val heard = s.output.heard; val flushes = s.output.flushes
        assertEquals(Phase.PAUSED, s.state.phase); assertEquals(Cause.CALL, s.state.cause)
        pass(10_000)
        assertEquals(heard, s.output.heard)
        s.rights.isGranted = false
        s.player.play(); pass(50)
        assertEquals(Phase.PAUSED, s.state.phase); assertEquals(Cause.CALL, s.state.cause)
        s.rights.isGranted = true
        s.player.play(); pass(50)
        assertEquals(Phase.PLAYING, s.state.phase); assertNull(s.state.cause)
        assertEquals(flushes, s.output.flushes) // nothing was skipped or repeated
    }

    @Test fun `says that it is getting ready`() = check(sentences(3)) { s ->
        s.engines.millisPerPiece = 2_000
        s.player.play(); pass(100)
        assertEquals(Phase.GETTING_READY, s.state.phase)
        pass(2_050)
        assertEquals(Phase.PLAYING, s.state.phase)
        pass(1_000)
        assertEquals(Phase.GETTING_READY, s.state.phase) // the second one is not there yet
    }

    @Test fun `the bar never runs backwards`() = check(sentences(200)) { s ->
        s.engines.millisPerPiece = 20; s.engines.sentencesPerPiece = 3
        val seen = mutableListOf<Float>()
        backgroundScope.launch { s.player.state.collect { seen += it.fraction } }
        s.player.play(); pass(60_000)
        assertEquals(seen.sorted(), seen)
        assertEquals(1f, seen.last())
    }

    @Test fun `the clock runs on in a long text, also after a change of voice`() = check(sentences(400)) { s ->
        // 18 characters a second, which is a fifth faster than the guess.
        s.engines.samplesPerCharacter = 24_000 / 18
        fun grows(): Double {
            val before = s.state.played
            pass(20_000)
            return (s.state.played - before).inWholeMilliseconds / 1000.0
        }
        s.player.jumpTo(200); s.player.play(); pass(100)
        assertEquals(20.0, grows(), 0.5)
        val fraction = s.state.fraction
        s.player.setVoice(eleanor); pass(100)
        assertEquals(fraction, s.state.fraction, 0.05f)
        assertEquals(20.0, grows(), 0.5)
    }

    @Test fun `saving makes what is missing and locks the player`() = check(sentences(150)) { s ->
        s.player.play(); pass(200); s.player.jumpTo(100); pass(100)
        val job = async { s.player.makeAll { _, _ -> } }
        pass(100)
        val sound = job.await()
        assertTrue((0 until sound.sentences).all { sound.size(it) > 0 })
        assertEquals(s.text.length * 240.0, (0 until sound.sentences).sumOf { sound.size(it) }.toDouble(), 1_000.0)
        assertTrue(s.state.isLocked)
        s.player.play(); s.player.jumpTo(3); pass(50)
        assertFalse(s.state.phase.isRunning); assertEquals(100, s.state.sentence)
        s.player.unlock(); s.player.play(); pass(50)
        assertEquals(Phase.PLAYING, s.state.phase)
    }

    @Test fun `a damaged model is reported and the player stops`() = check("Hello there.") { s ->
        val faults = mutableListOf<EngineFault.Kind>()
        backgroundScope.launch { s.player.faults.collect { faults += it } }
        s.engines.fault = EngineFault(EngineFault.Kind.DAMAGED)
        runCurrent(); s.player.play(); pass(100)
        assertEquals(listOf(EngineFault.Kind.DAMAGED), faults)
        assertFalse(s.state.phase.isRunning)
        s.engines.fault = EngineFault(EngineFault.Kind.OTHER)
        s.player.play(); pass(100)
        assertEquals(Cause.FAILED, s.state.cause)
    }

    @Test fun `the sound fades out, then pauses at full volume`() = check(sentences(200)) { s ->
        s.player.play(); pass(1_000)
        s.player.fadeOut(); pass(2_500)
        assertEquals(0.5f, s.output.volume, 0.1f)
        pass(3_000)
        assertEquals(Phase.PAUSED, s.state.phase); assertEquals(1f, s.output.volume)
    }
}
