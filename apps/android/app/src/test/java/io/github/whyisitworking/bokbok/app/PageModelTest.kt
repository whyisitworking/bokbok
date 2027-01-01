package io.github.whyisitworking.bokbok.app

import android.database.sqlite.SQLiteFullException
import io.github.whyisitworking.bokbok.app.books.BookChapter
import io.github.whyisitworking.bokbok.app.books.FileReader
import io.github.whyisitworking.bokbok.app.books.ReadFile
import io.github.whyisitworking.bokbok.app.data.Choices
import io.github.whyisitworking.bokbok.app.data.Library
import io.github.whyisitworking.bokbok.app.data.VoiceShelf
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.Downloads
import io.github.whyisitworking.bokbok.app.page.AppPageModel
import io.github.whyisitworking.bokbok.app.page.Notice
import io.github.whyisitworking.bokbok.app.page.Sheet
import io.github.whyisitworking.bokbok.app.play.MadeIn
import io.github.whyisitworking.bokbok.app.play.Phase
import io.github.whyisitworking.bokbok.app.play.PlayerState
import io.github.whyisitworking.bokbok.app.play.Sleep
import io.github.whyisitworking.bokbok.app.play.SleepTimer
import io.github.whyisitworking.bokbok.app.voice.DEFAULT_VOICE
import io.github.whyisitworking.bokbok.app.voice.EngineFault
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import io.github.whyisitworking.bokbok.app.voice.builtInVoices
import java.io.File
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PageModelTest {
    private class FakeDownloads : Downloads {
        override val states = MutableStateFlow(Download.entries.associateWith<Download, DownloadState> { DownloadState.Absent })
        val calls = mutableListOf<String>()
        var wifi = true
        override fun size(download: Download) = 364_000_000L
        override val picoSize = 55_000_000L
        override fun isOnWifi() = wifi
        override fun start(download: Download, mobileToo: Boolean) { calls += "start $download $mobileToo" }
        override fun cancel(download: Download) { calls += "cancel $download" }
        override suspend fun delete(download: Download) { calls += "delete $download" }
        fun set(download: Download, state: DownloadState) { states.value += download to state }
    }
    private class FakeShelf : VoiceShelf {
        override val voices = MutableStateFlow<List<Voice>>(emptyList())
        override val folder = File("")
        override suspend fun add(voice: Voice) { voices.value += voice }
        override suspend fun delete(voice: Voice) { voices.value -= voice }
    }
    private class FakeSleep(var stops: Boolean = false) : SleepTimer {
        override val state = MutableStateFlow<Sleep>(Sleep.Off)
        override fun set(sleep: Sleep) { state.value = sleep }
        override fun stopsAtChapterEnd() = stops
    }
    private class FullLibrary(private val inner: Library) : Library by inner {
        var isFull = false
        override suspend fun addText(text: String) = if (isFull) throw SQLiteFullException() else inner.addText(text)
    }
    private class Setup(test: TestScope, first: Choices = Choices(), prepare: suspend (FakeLibrary) -> Unit = {}) {
        val library = FakeLibrary().also { runBlocking { prepare(it) } }
        val player = FakePlayer(); val downloads = FakeDownloads(); val sleep = FakeSleep()
        val preferences = FakePreferences(first)
        var file: ReadFile = ReadFile.NoText
        val full = FullLibrary(library)
        val page = AppPageModel(test.backgroundScope, full, FakeShelf(), preferences, player, sleep, downloads,
            object : FileReader { override suspend fun read(file: File, name: String) = this@Setup.file }, "Hello there. I am Otis.")
        val state get() = page.state.value
        fun finish() { player.state.value = player.state.value.copy(phase = Phase.FINISHED) }
        fun playing(sentence: Int) { player.state.value = PlayerState(Phase.PLAYING, sentence) }
    }
    private val book = listOf(BookChapter("One", "One. First. Words."), BookChapter("Two", "Two. Second. Words."))
    private val kokoro = builtInVoices(Model.KOKORO).first()
    private fun TestScope.settle() { advanceTimeBy(1_000); runCurrent() }

    @Test fun `the first opening has a text ready to play`() = runTest {
        val s = Setup(this); settle()
        assertEquals("Hello there. I am Otis.", s.state.text)
        assertTrue("open 'Hello there. I am Otis.' PICO/otis 1.0 0" in s.player.calls)
        assertEquals(s.state.item!!.id, s.preferences.choices.value.openItem)
    }

    @Test fun `a typed text is kept without asking`() = runTest {
        val s = Setup(this); settle()
        s.page.newText(); settle()
        assertEquals(Notice.LastTextInRecent, s.state.notice); assertEquals("", s.state.text)
        s.page.typed("My script.", 10); settle()
        assertEquals("My script.", s.library.text(s.state.item!!.id))
        assertEquals(2, s.library.recent.first().size)
        s.page.newText(); settle(); s.page.acceptNotice(); settle()
        assertEquals("My script.", s.state.text)
    }

    @Test fun `pasting over a text does not lose it`() = runTest {
        val s = Setup(this); settle()
        val old = s.state.item!!.id
        s.page.typed("Something else entirely, from another place.", 5); settle()
        assertEquals("Hello there. I am Otis.", s.library.text(old))
        assertNotEquals(old, s.state.item!!.id)
        s.page.typed("Something else entirely, from another place!", 5); settle()
        assertEquals(2, s.library.recent.first().size) // a small change is the same text
    }

    @Test fun `play after editing starts at the cursor, a new text at the beginning`() = runTest {
        val s = Setup(this); settle()
        s.page.newText(); s.page.typed("One here. Two here. Three here.", 31); s.page.playOrPause(); settle()
        assertEquals(listOf("open 'One here. Two here. Three here.' PICO/otis 1.0 0", "play"), s.player.calls.takeLast(2))
        assertFalse(s.state.isEditing)
        s.playing(0); settle(); s.page.edit(); settle()
        assertTrue(s.state.isEditing); assertEquals("pause null", s.player.calls.last())
        s.page.typed("One here. Two there. Three here.", 15); s.page.playOrPause(); settle()
        assertEquals("open 'One here. Two there. Three here.' PICO/otis 1.0 1", s.player.calls[s.player.calls.lastIndex - 1])
    }

    @Test fun `a book goes on with the next chapter and keeps the place`() = runTest {
        val s = Setup(this); settle()
        s.file = ReadFile.Book("Alice", book)
        s.page.openFile(File.createTempFile("alice", ""), "alice.epub"); settle()
        assertEquals(2, s.state.chapters.size); assertFalse(s.state.isEditing)
        s.page.playOrPause(); s.playing(2); settle(); s.page.store(); settle()
        val id = s.state.item!!.id
        assertEquals(2, s.library.find(id)!!.sentence)
        s.finish(); settle()
        assertEquals(listOf("open 'Two. Second. Words.' PICO/otis 1.0 0", "play"), s.player.calls.takeLast(2))
        s.sleep.stops = true
        s.page.openChapter(0); settle(); s.page.playOrPause(); settle(); s.finish(); settle()
        assertEquals("open 'Two. Second. Words.' PICO/otis 1.0 0", s.player.calls.last()) // ready, but silent
    }

    @Test fun `a book opens where it was, with its own voice`() = runTest {
        val s = Setup(this, Choices(openItem = 1)) { library ->
            library.addBook("Alice", book)
            library.update(1) { it.copy(chapter = 1, sentence = 2, voice = "KOKORO/af_heart", speed = 1.2f) }
        }
        settle()
        assertEquals("open 'Two. Second. Words.' KOKORO/af_heart 1.2 2", s.player.calls.last())
        s.page.newText(); settle()
        assertEquals(DEFAULT_VOICE, s.state.voice) // the book's voice stays with the book
    }

    @Test fun `mobile data needs a yes, and a ready voice is only offered`() = runTest {
        val s = Setup(this); settle()
        s.downloads.wifi = false
        s.page.get(Download.KOKORO, kokoro)
        assertEquals(Sheet.MobileData(listOf(Download.KOKORO), kokoro), s.state.sheet); assertEquals(emptyList<String>(), s.downloads.calls)
        s.page.getAnyway(listOf(Download.KOKORO), kokoro, mobileToo = false)
        assertEquals(listOf("start KOKORO false"), s.downloads.calls); assertNull(s.state.sheet)
        s.downloads.set(Download.KOKORO, DownloadState.WaitingForWifi); settle()
        assertEquals(Notice.Downloading(Download.KOKORO), s.state.notice)
        s.downloads.set(Download.KOKORO, DownloadState.Ready); settle()
        assertEquals(Notice.DownloadReady(kokoro), s.state.notice); assertEquals(DEFAULT_VOICE, s.state.voice)
        s.page.acceptNotice(); settle()
        assertEquals(kokoro, s.state.voice); assertEquals("setVoice KOKORO/af_heart", s.player.calls.last())
        assertEquals("KOKORO/af_heart", s.preferences.choices.value.voice); assertNull(s.state.notice)
    }

    @Test fun `a full phone and a damaged model are told`() = runTest {
        val s = Setup(this, Choices(voice = "KOKORO/af_heart")); settle()
        s.page.get(Download.KOKORO); s.downloads.set(Download.KOKORO, DownloadState.NoSpace(364, 210)); settle()
        assertEquals(Sheet.NoSpace(Download.KOKORO, 364, 210), s.state.sheet)
        s.page.show(null)
        s.player.faults.emit(EngineFault.Kind.DAMAGED); settle()
        assertEquals(Sheet.Damaged(Model.KOKORO, isMissing = false), s.state.sheet)
        assertTrue("delete KOKORO" in s.downloads.calls)
    }

    @Test fun `text from elsewhere plays or waits`() = runTest {
        val s = Setup(this); settle()
        s.page.openText("Spin the wheel.", playsAtOnce = true); settle()
        assertEquals("play", s.player.calls.last())
        s.page.openText("Another one.", playsAtOnce = false); settle()
        assertEquals("open 'Another one.' PICO/otis 1.0 0", s.player.calls.last()); assertEquals(Notice.LastTextInRecent, s.state.notice)
        s.page.openText(" https://example.com/a?b=c ", playsAtOnce = false); settle()
        assertEquals(Sheet.OnlyLink, s.state.sheet); assertEquals("Another one.", s.state.text)
        s.page.openFile(File.createTempFile("scan", ""), "Scan 12.pdf"); settle()
        assertEquals(Sheet.NoText("Scan 12.pdf"), s.state.sheet)
    }

    @Test fun `tells once how fast it was`() = runTest {
        val s = Setup(this); settle()
        fun end() { s.player.state.value = PlayerState(Phase.FINISHED, madeIn = MadeIn(7.seconds, 0.2.seconds)) }
        s.page.playOrPause(); settle(); end(); settle()
        assertTrue(s.state.tellsSpeed); assertTrue(s.state.isEditing)
        s.page.playOrPause(); settle(); assertFalse(s.state.tellsSpeed); end(); settle()
        assertFalse(s.state.tellsSpeed)
    }

    @Test fun `tapping the open text in Recent changes nothing`() = runTest {
        val s = Setup(this); settle()
        s.page.playOrPause(); settle()
        val calls = s.player.calls.toList()
        s.page.open(s.state.item!!.id); settle()
        assertEquals(calls, s.player.calls)
    }

    @Test fun `the place of a book is the one from when it was stored`() = runTest {
        val s = Setup(this); settle()
        s.file = ReadFile.Book("Alice", book)
        s.page.openFile(File.createTempFile("alice", ""), "alice.epub"); settle()
        s.page.playOrPause(); settle(); s.playing(2); s.page.store()
        s.player.open("Another text.", DEFAULT_VOICE, 1f) // the player has moved on before the job runs
        settle()
        assertEquals(2, s.library.find(s.state.item!!.id)!!.sentence)
    }

    @Test fun `a full phone keeps the typed text and speaks it`() = runTest {
        val s = Setup(this); settle()
        s.page.newText(); settle()
        s.full.isFull = true
        s.page.typed("My script.", 10); settle()
        assertEquals("pause FULL", s.player.calls.last())
        s.page.playOrPause(); settle()
        assertTrue("open 'My script.' PICO/otis 1.0 0" in s.player.calls); assertEquals("play", s.player.calls.last())
        s.page.newText(); settle()
        assertEquals("My script.", s.state.text)
    }
}
