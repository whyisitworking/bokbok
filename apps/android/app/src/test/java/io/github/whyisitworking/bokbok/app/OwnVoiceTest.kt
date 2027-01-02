package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.data.VoiceShelf
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.Downloads
import io.github.whyisitworking.bokbok.app.voice.Microphone
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.OwnStep
import io.github.whyisitworking.bokbok.app.voice.OwnVoiceMaker
import io.github.whyisitworking.bokbok.app.voice.Voice
import java.io.File
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class OwnVoiceTest {
    private class Fake(var seconds: Float?) : Microphone {
        override suspend fun record(onSeconds: (Float) -> Unit) = seconds?.let { onSeconds(it); FloatArray((it * 48_000).toInt()) { 0.1f } }
        override fun stop() = Unit
    }
    private class Ready(vararg there: Download) : Downloads {
        override val states = MutableStateFlow(Download.entries.associateWith { if (it in there) DownloadState.Ready else DownloadState.Absent })
        override fun size(download: Download) = 100L
        override val picoSize = 1L
        override fun isOnWifi() = true
        override fun start(download: Download, mobileToo: Boolean) = Unit
        override fun cancel(download: Download) = Unit
        override suspend fun delete(download: Download) = Unit
    }
    private class Shelf : VoiceShelf {
        override val voices = MutableStateFlow<List<Voice>>(emptyList())
        override val folder = File("voices")
        override suspend fun add(voice: Voice) { voices.value += voice }
        override suspend fun delete(voice: Voice) = Unit
    }

    @Test fun `a short recording is not used`() = runTest {
        val maker = OwnVoiceMaker(backgroundScope, Fake(4f), Ready(), Shelf(), { _, _, _ -> })
        maker.start(); maker.record(); runCurrent()
        assertEquals(OwnStep.Read(OwnStep.Problem.TooShort(4)), maker.step.value); assertNull(maker.recording)
    }

    @Test fun `waits for the downloads, makes the voice and forgets the recording`() = runTest {
        val downloads = Ready(Download.CHATTERBOX); val shelf = Shelf(); val made = mutableListOf<String>()
        val maker = OwnVoiceMaker(backgroundScope, Fake(15f), downloads, shelf, { _, name, file -> made += "$name ${file.name}" }, { 77 })
        maker.start(); maker.record(); runCurrent()
        assertEquals(OwnStep.Listen(15f), maker.step.value)
        maker.make("Me"); runCurrent()
        assertTrue(maker.step.value is OwnStep.Downloading); assertTrue(made.isEmpty())
        downloads.states.value += Download.VOICE_MAKER to DownloadState.Ready; runCurrent()
        assertEquals(listOf("own-77 own-77.cbv"), made)
        val voice = Voice(Model.CHATTERBOX, "own-77", "Me", "own-77.cbv")
        assertEquals(OwnStep.Ready(voice), maker.step.value); assertEquals(listOf(voice), shelf.voices.value); assertNull(maker.recording)
    }

    @Test fun `a useless recording can be made again`() = runTest {
        val maker = OwnVoiceMaker(backgroundScope, Fake(15f), Ready(Download.CHATTERBOX, Download.VOICE_MAKER), Shelf(), { _, _, _ -> throw IllegalStateException() })
        maker.start(); maker.record(); runCurrent(); maker.make("Me"); runCurrent()
        assertEquals(OwnStep.Read(OwnStep.Problem.NoVoice), maker.step.value)
    }

    @Test fun `with only Turbo there, no other Chatterbox is asked for`() = runTest {
        val maker = OwnVoiceMaker(backgroundScope, Fake(15f), Ready(Download.TURBO), Shelf(), { _, _, _ -> }, { 77 })
        assertEquals(listOf(Download.VOICE_MAKER), maker.missing)
    }
}
