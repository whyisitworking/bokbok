package io.github.whyisitworking.bokbok.app.ui.page

import android.content.res.Configuration
import android.os.Build
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.focusTarget
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.layout.Measurable
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.tooling.preview.PreviewParameter
import androidx.compose.ui.tooling.preview.PreviewParameterProvider
import androidx.compose.ui.unit.Constraints
import io.github.whyisitworking.bokbok.app.R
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
import io.github.whyisitworking.bokbok.app.text.splitSentences
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.parts.IconAction
import io.github.whyisitworking.bokbok.app.ui.parts.PageHeader
import io.github.whyisitworking.bokbok.app.ui.parts.SoftButton
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds

class PageActions(
    val newText: () -> Unit, val recent: () -> Unit, val settings: () -> Unit, val leaveBook: () -> Unit, val chapters: () -> Unit,
    val paste: () -> Unit, val openFile: () -> Unit, val typed: (String, Int) -> Unit, val edit: () -> Unit,
    val playOrPause: () -> Unit, val jumpBy: (Int) -> Unit, val jumpTo: (Int) -> Unit, val jumpToFraction: (Float) -> Unit,
    val voice: () -> Unit, val speed: () -> Unit, val sleep: () -> Unit, val save: () -> Unit,
    val closeNotice: () -> Unit, val acceptNotice: () -> Unit,
)

/** The one page: the header, the text, a notice if there is one, and the player. */
@Composable
fun PageScreen(
    page: PageState, player: PlayerState, sentences: List<IntRange>, sleep: Sleep, download: DownloadState?, actions: PageActions,
) {
    val isBook = page.item?.isBook == true
    val isEmpty = page.item == null && page.text.isEmpty() && page.opening == null
    // The keyboard comes up for the pencil, and when a text gives way to a new page; else only by a tap.
    var wantsFocus by remember { mutableStateOf(false) }
    var hadText by rememberSaveable { mutableStateOf(false) }
    LaunchedEffect(isEmpty) {
        if (isEmpty && hadText) wantsFocus = true
        hadText = !isEmpty
    }
    var asked by remember { mutableIntStateOf(0) }
    // The player opens a new text on another thread, so its sentence is only known to be of the text that was just read.
    var read by remember { mutableStateOf<String?>(null) }

    Surface(
        Modifier.fillMaxSize(),
        color = MaterialTheme.colorScheme.surface,
        contentColor = MaterialTheme.colorScheme.onSurface,
    ) {
        Column(Modifier.safeDrawingPadding(), horizontalAlignment = Alignment.CenterHorizontally) {
            TakesFirstFocus()
            Column(Modifier.widthIn(max = Size.content).fillMaxSize()) {
                Header(page, actions)
                PageBody(
                    Modifier.weight(1f).fillMaxWidth(),
                    text = {
                        val opening = page.opening
                        if (opening != null) {
                            Text(
                                stringResource(R.string.opening_file, opening),
                                Modifier.padding(start = Space.l, top = Space.s, end = Space.l),
                                style = MaterialTheme.typography.headlineSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        } else if (page.isEditing) {
                            TextBox(
                                page.text,
                                cursor = sentences.getOrNull(player.sentence)?.first?.takeIf { read == page.text } ?: 0,
                                readOnly = player.isLocked,
                                wantsFocus = wantsFocus,
                                onFocused = { wantsFocus = false },
                                onTyped = actions.typed,
                            )
                        } else {
                            SideEffect { read = page.text }
                            ReadingText(page.text, sentences, player, isBook, asked, onJump = {
                                asked++
                                actions.jumpTo(it)
                            })
                        }
                    },
                    notice = { PageNotice(page, download, actions, Modifier.padding(horizontal = Space.l)) },
                    buttons = {
                        if (page.isEditing && page.text.isEmpty() && page.opening == null) {
                            Row(Modifier.padding(horizontal = Space.l), horizontalArrangement = Arrangement.spacedBy(Space.s)) {
                                val half = Modifier.weight(1f)
                                SoftButton(stringResource(R.string.paste), actions.paste, R.drawable.ic_content_paste, modifier = half)
                                SoftButton(stringResource(R.string.open_file), actions.openFile, R.drawable.ic_folder_open, modifier = half)
                            }
                        }
                    },
                ) {
                    PlayerBlock(
                        page, player, sleep, actions,
                        onPencil = {
                            wantsFocus = true
                            actions.edit()
                        },
                        onAsked = { asked++ },
                    )
                }
            }
        }
    }
}

@Composable
private fun Header(page: PageState, actions: PageActions) {
    val item = page.item
    val recent: @Composable (Boolean) -> Unit = { atEnd ->
        IconAction(
            R.drawable.ic_history, stringResource(R.string.recent_texts), actions.recent,
            atEnd = atEnd, modifier = Modifier.testTag("recent"),
        )
    }
    if (item?.isBook == true) {
        PageHeader(
            item.title,
            onBack = actions.leaveBook,
            line = stringResource(R.string.chapter_of, item.chapter + 1, page.chapters.size),
            actions = {
                recent(false)
                IconAction(
                    R.drawable.ic_toc, stringResource(R.string.chapters), actions.chapters,
                    atEnd = true, modifier = Modifier.testTag("chapters"),
                )
            },
        )
    } else {
        PageHeader(
            stringResource(R.string.app_name),
            actions = {
                IconAction(R.drawable.ic_add, stringResource(R.string.new_text), actions.newText, modifier = Modifier.testTag("new"))
                recent(false)
                IconAction(
                    R.drawable.ic_settings, stringResource(R.string.settings), actions.settings,
                    atEnd = true, modifier = Modifier.testTag("settings"),
                )
            },
        )
    }
}

/** Android before 9 gives the focus to the first thing that can be typed in, and the keyboard comes up with it. */
@Composable
internal fun TakesFirstFocus() {
    // Something without a size is passed over.
    if (Build.VERSION.SDK_INT < 28) Box(Modifier.size(Size.line).focusTarget())
}

/**
 * The text, and below it the notice, the buttons and the player. The text comes first where there is little room. Under
 * a keyboard the notice goes, and then whatever would leave less than two lines: the player first of all, as it is the
 * largest. Without a keyboard the notice goes if it would leave less than three.
 */
@Composable
private fun PageBody(
    modifier: Modifier, text: @Composable () -> Unit, notice: @Composable () -> Unit, buttons: @Composable () -> Unit,
    player: @Composable () -> Unit,
) {
    val keyboardUp = WindowInsets.ime.getBottom(LocalDensity.current) > 0
    val lineHeight = MaterialTheme.typography.headlineSmall.lineHeight
    Layout(listOf(text, notice, buttons, player), modifier) { (texts, notices, buttonRows, players), constraints ->
        val loose = constraints.copy(minHeight = 0)
        val gap = Space.l.roundToPx()
        val line = lineHeight.roundToPx()
        var left = constraints.maxHeight
        /** [lines] of text must stay, or it is left out. Null: it is shown whatever the text keeps. */
        fun below(measurables: List<Measurable>, space: Int, lines: Int?) = measurables.firstOrNull()?.measure(loose)
            ?.takeIf { lines == null || left - it.height - space >= Space.s.roundToPx() + lines * line }
            ?.also { left = (left - it.height - space).coerceAtLeast(0) }
        val controls = below(players, 0, if (keyboardUp) 2 else null)
        val row = below(buttonRows, gap, if (keyboardUp) 2 else null)
        val card = if (keyboardUp) null else below(notices, gap, 3)
        val words = texts.first().measure(Constraints.fixed(constraints.maxWidth, left))
        layout(constraints.maxWidth, constraints.maxHeight) {
            words.place(0, 0)
            card?.place(0, left + gap)
            val bottom = constraints.maxHeight - (controls?.height ?: 0)
            row?.place(0, bottom - row.height)
            controls?.place((constraints.maxWidth - controls.width) / 2, bottom)
        }
    }
}

/** The text while it can be typed in, with the same edges as ReadingText. */
@Composable
private fun TextBox(
    text: String, cursor: Int, readOnly: Boolean, wantsFocus: Boolean, onFocused: () -> Unit, onTyped: (String, Int) -> Unit,
) {
    var field by remember { mutableStateOf(TextFieldValue(text, TextRange(cursor.coerceIn(0, text.length)))) }
    // Only a new text from outside replaces the field: the one in the state may be a keystroke behind.
    var seen by remember { mutableStateOf(text) }
    if (text != seen) {
        seen = text
        if (text != field.text) field = TextFieldValue(text, TextRange(0))
    }
    val focus = remember { FocusRequester() }
    LaunchedEffect(wantsFocus) {
        if (wantsFocus) {
            focus.requestFocus()
            onFocused()
        }
    }
    val style = MaterialTheme.typography.headlineSmall
    BasicTextField(
        value = field,
        onValueChange = {
            val changed = it.text != field.text || it.selection != field.selection
            field = it
            if (changed) onTyped(it.text, it.selection.end)
        },
        modifier = Modifier.fillMaxSize().padding(start = Space.l, top = Space.s, end = Space.l).focusRequester(focus),
        readOnly = readOnly,
        textStyle = style.copy(color = MaterialTheme.colorScheme.onSurface),
        cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
        decorationBox = { inner ->
            Box {
                if (field.text.isEmpty()) {
                    Text(stringResource(R.string.empty_hint), style = style, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                inner()
            }
        },
    )
}

private class Shown(
    val name: String, val page: PageState, val player: PlayerState = PlayerState(), val sleep: Sleep = Sleep.Off,
    val download: DownloadState? = null,
)

/** The states of the board. Names of voices and books are examples. */
private class Boards : PreviewParameterProvider<Shown> {
    private val sample = "Hello there. I am Otis, and I speak from your phone, with no internet. " +
        "Change this text to anything you like."
    private val script = "Welcome back to the channel. Today we are fixing a bike that has not moved in ten years. " +
        "First, let us see if the wheels still turn."
    private val alice = "Down the Rabbit-Hole\nAlice was beginning to get very tired of sitting by her sister on the bank, " +
        "and of having nothing to do: once or twice she had peeped into the book her sister was reading,"

    private fun text(words: String = script, editing: Boolean = true) = PageState(Item(1, false, "Welcome", 0), words, editing)

    private val book = PageState(
        Item(2, true, "Alice in Wonderland", 0), alice, false, List(12) { ChapterInfo("Down the Rabbit-Hole", 9000) }, speed = 1.2f,
    )

    private fun player(
        phase: Phase, words: String = script, word: String? = null, total: Int = 8, cause: Cause? = null, made: MadeIn? = null,
    ): PlayerState {
        val at = word?.let { words.indexOf(it) } ?: -1
        val sentence = if (phase == Phase.READY || phase == Phase.GETTING_READY) 0 else 1
        val done = at.coerceAtLeast(0)
        return PlayerState(
            phase, sentence, if (at < 0) null else at until at + word!!.length, done,
            if (at < 0) 0.seconds else 3.seconds, total.seconds, if (at < 0) 0f else 0.38f, cause, made,
        )
    }

    private fun notice(name: String, notice: Notice, download: DownloadState? = null) =
        Shown(name, text().copy(notice = notice), player(Phase.READY), download = download)

    private val megabyte = 1_000_000L

    override val values = sequenceOf(
        Shown("Main", text(sample), player(Phase.READY, total = 7)),
        Shown("Preparing", text(sample, false), player(Phase.GETTING_READY, sample, total = 7)),
        Shown("Playing", text(sample, false), player(Phase.PLAYING, sample, "phone,", 7)),
        Shown(
            "Done", text(sample).copy(tellsSpeed = true),
            player(Phase.FINISHED, sample, total = 7, made = MadeIn(7.seconds, 200.milliseconds)),
        ),
        Shown("Empty", PageState(notice = Notice.LastTextInRecent)),
        Shown("Typing", text("Welcome back to the channel. Today we are fixing a bike"), player(Phase.READY, total = 4)),
        Shown("Script", text(), player(Phase.READY)),
        Shown("Paused", text(editing = false), player(Phase.PAUSED, word = "fixing")),
        Shown(
            "NotEnglish",
            text("Bienvenue sur la chaîne. Aujourd’hui, nous réparons un vélo.").copy(isEnglish = false),
            player(Phase.READY, total = 4),
        ),
        notice("Waiting", Notice.Downloading(Download.KOKORO), DownloadState.WaitingForWifi),
        notice("Downloading", Notice.Downloading(Download.KOKORO), DownloadState.Running(142 * megabyte, 364 * megabyte)),
        notice("DownloadReady", Notice.DownloadReady(Voice(Model.KOKORO, "heart", "Heart"))),
        notice("DownloadStopped", Notice.Downloading(Download.KOKORO), DownloadState.Stopped(142 * megabyte, 364 * megabyte)),
        Shown("Call", text(editing = false), player(Phase.PAUSED, word = "fixing", cause = Cause.CALL)),
        Shown("Slower", text(editing = false).copy(notice = Notice.GpuStopped), player(Phase.PLAYING, word = "fixing")),
        Shown("Book", book, player(Phase.READY, alice, total = 722)),
        Shown("BookPlaying", book, player(Phase.PLAYING, alice, "sister", 722)),
        Shown("BookTimer", book, player(Phase.PLAYING, alice, "sister", 722), Sleep.Minutes(24)),
        Shown("BookBack", book, player(Phase.PAUSED, alice, "sister", 722)),
    )

    override fun getDisplayName(index: Int) = values.elementAt(index).name
}

@Preview(name = "Light", widthDp = 390, heightDp = 844)
@Composable
private fun LightPage(@PreviewParameter(Boards::class) shown: Shown) = Sample(shown)

@Preview(name = "Dark", widthDp = 390, heightDp = 844, uiMode = Configuration.UI_MODE_NIGHT_YES)
@Composable
private fun DarkPage(@PreviewParameter(Boards::class) shown: Shown) = Sample(shown)

@Composable
private fun Sample(shown: Shown) = BokbokTheme {
    val nothing = PageActions({}, {}, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
    PageScreen(shown.page, shown.player, splitSentences(shown.page.text), shown.sleep, shown.download, nothing)
}
