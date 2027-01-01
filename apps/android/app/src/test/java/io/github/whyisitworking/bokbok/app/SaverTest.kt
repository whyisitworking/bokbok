package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.play.MadeSound
import io.github.whyisitworking.bokbok.app.save.AppSaver
import io.github.whyisitworking.bokbok.app.save.AudioWriter
import io.github.whyisitworking.bokbok.app.save.DownloadFolder
import io.github.whyisitworking.bokbok.app.save.SaveRequest
import io.github.whyisitworking.bokbok.app.save.SaveState
import io.github.whyisitworking.bokbok.app.save.freeName
import io.github.whyisitworking.bokbok.app.save.suggestedName
import io.github.whyisitworking.bokbok.app.voice.Word
import java.io.IOException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SaverTest {
    private class File(override val name: String) : DownloadFolder.Target {
        override val file get() = error("not in this test")
        var isShown = false; var isDeleted = false; var text = ""; var samples = 0; var isFinished = false
        override fun show(): String { isShown = true; return "content://$name" }
        override fun delete() { isDeleted = true }
    }
    private val files = mutableListOf<File>()
    private var full = false
    private val player = FakePlayer().apply {
        made = object : MadeSound {
            override val sentences = 2
            override fun size(sentence: Int) = 30_000
            override fun read(sentence: Int, from: Int, into: ShortArray) = minOf(into.size, 30_000 - from)
            override fun words(sentence: Int) = listOf(Word(0..1, 0, 9000))
        }
    }
    private val saver = AppSaver(player, "Bokbok", {}, {},
        create = { name, _ -> File(if (files.isEmpty()) "$name (1)" else name).also { files += it } },
        writer = { target, _ -> object : AudioWriter {
            override fun write(samples: ShortArray, count: Int) { if (full) throw IOException("full"); (target as File).samples += count }
            override fun finish() { (target as File).isFinished = true }
            override fun close() = Unit
        } },
        writeText = { target, text -> (target as File).text = text })

    @Test fun `audio and captions appear together, with one name`() = runTest {
        saver.start(SaveRequest("My/clip", true, true), "Hi there"); saver.run()
        assertEquals(listOf("My clip (1)", "My clip (1)"), files.map { it.name })
        assertEquals(60_000, files[0].samples); assertTrue(files.all { it.isShown }); assertTrue(files[0].isFinished)
        assertTrue("Hi" in files[1].text)
        assertEquals(2.5, (saver.state.value as SaveState.Done).length.inWholeMilliseconds / 1000.0, 0.01)
        assertEquals("unlock", player.calls.last())
    }

    @Test fun `a full phone leaves nothing behind`() = runTest {
        full = true
        saver.start(SaveRequest("Clip", false, true), "Hi there"); saver.run()
        assertTrue(saver.state.value is SaveState.Full)
        assertTrue(files.all { it.isDeleted && !it.isShown }); assertEquals("unlock", player.calls.last())
    }

    @Test fun `cancelling leaves nothing behind`() = runTest {
        player.makeFault = CancellationException()
        saver.start(SaveRequest("Clip", false, false), "Hi there")
        runCatching { saver.run() }
        assertEquals(SaveState.None, saver.state.value); assertTrue(files.all { it.isDeleted }); assertEquals("unlock", player.calls.last())
    }

    @Test fun `audio gets a number if the name of its captions is taken`() {
        assertEquals("x (1)", freeName("x", listOf("wav", "srt")) { it == "x.srt" })
    }

    @Test fun `suggests the first words as a name`() {
        assertEquals("Welcome back to the channel", suggestedName("Welcome back to the channel. Today we are fixing a bike."))
        assertEquals("And then we went on and on and on until", suggestedName("And then we went on and on and on until the night came"))
    }
}
