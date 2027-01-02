package io.github.whyisitworking.bokbok.app

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.getUnclippedBoundsInRoot
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import io.github.whyisitworking.bokbok.app.data.ChapterInfo
import io.github.whyisitworking.bokbok.app.data.Item
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.page.Notice
import io.github.whyisitworking.bokbok.app.page.PageState
import io.github.whyisitworking.bokbok.app.play.Cause
import io.github.whyisitworking.bokbok.app.play.MadeIn
import io.github.whyisitworking.bokbok.app.play.Phase
import io.github.whyisitworking.bokbok.app.play.PlayerState
import io.github.whyisitworking.bokbok.app.play.Sleep
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.page.PageActions
import io.github.whyisitworking.bokbok.app.ui.page.PageScreen
import io.github.whyisitworking.bokbok.app.ui.voice.VoiceActions
import io.github.whyisitworking.bokbok.app.ui.voice.VoiceSheet
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import io.github.whyisitworking.bokbok.app.voice.builtInVoices
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class ControlsStayTest {
    @get:Rule val compose = createComposeRule()
    private val text = "Welcome back to the channel. Today we are fixing a bike. First, let us see if the wheels still turn."
    private val item = Item(1, false, "Welcome", 0)
    private val minute = 1.minutes
    private val script = PageState(item, text)
    private val reading = script.copy(isEditing = false)
    private val book = PageState(item.copy(isBook = true, title = "Alice in Wonderland"), text, false, List(12) { ChapterInfo("Down the Rabbit-Hole", 9000) })
    private fun player(phase: Phase, cause: Cause? = null, madeIn: MadeIn? = null) =
        PlayerState(phase, 1, 29..33, 29, 3.seconds, minute, 0.38f, cause, madeIn)
    private val states = listOf(
        Triple(PageState(), PlayerState(), Sleep.Off),
        Triple(script, player(Phase.READY), Sleep.Off),
        Triple(reading, player(Phase.GETTING_READY), Sleep.Off),
        Triple(reading, player(Phase.PLAYING), Sleep.Off),
        Triple(reading, player(Phase.PAUSED, Cause.HEADPHONES), Sleep.Off),
        Triple(script.copy(tellsSpeed = true), player(Phase.FINISHED, madeIn = MadeIn(7.seconds, 0.2.seconds)), Sleep.Off),
        Triple(script.copy(voice = Voice(Model.CHATTERBOX, "original", "Chatterbox"), notice = Notice.LastTextInRecent), player(Phase.READY), Sleep.Off),
        Triple(reading.copy(voice = Voice(Model.PICO, "x", "A very long name for a mix of two voices"), isEnglish = false), player(Phase.PLAYING), Sleep.Off),
        Triple(book, player(Phase.PLAYING), Sleep.Off),
        Triple(book, player(Phase.PLAYING), Sleep.Minutes(24)),
        Triple(book, player(Phase.PLAYING), Sleep.EndOfChapter),
    )

    @Test fun noControlMoves() {
        var shown by mutableStateOf(states.first())
        val nothing = PageActions({}, {}, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        compose.setContent { BokbokTheme { PageScreen(shown.first, shown.second, emptyList(), shown.third, null, nothing) } }
        // Where each begins, and how high it is. The voice button may be wider; speed is a word.
        fun places() = listOf("bar", "voice", "speed", "back10", "play", "forward10", "save", "recent").associateWith {
            compose.onNodeWithTag(it, useUnmergedTree = true).getUnclippedBoundsInRoot().run { Triple(left, top, bottom) }
        }
        val first = places()
        for (state in states) {
            shown = state
            compose.waitForIdle()
            assertEquals("$state", first - "recent", places() - "recent")
            assertEquals("$state", first.getValue("recent").second, places().getValue("recent").second)
        }
    }

    @Test fun nothingMovesBetweenNanoAndTurbo() {
        val chosen = builtInVoices(Model.CHATTERBOX).first()
        val actions = VoiceActions({}, {}, {}, { _, _ -> }, {}, {}, {})
        compose.setContent {
            BokbokTheme { VoiceSheet(chosen, emptyList(), mapOf(Download.CHATTERBOX to DownloadState.Ready), { 769_000_000 }, true, null, actions) }
        }
        fun places() = listOf("Kitten", "Nano", "Turbo", "Add your own voice").map { compose.onNodeWithText(it).getUnclippedBoundsInRoot() }
        val first = places()
        compose.onNodeWithText("Get Chatterbox", substring = true).assertDoesNotExist()
        compose.onNodeWithText("Turbo").performClick()
        compose.onNodeWithText("Get Chatterbox Turbo, 769 MB").assertIsDisplayed()
        assertEquals(first, places())
    }
}
