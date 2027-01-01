package io.github.whyisitworking.bokbok.app.ui.page

import androidx.compose.foundation.gestures.animateScrollBy
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.DragInteraction
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.unit.IntOffset
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.play.Phase
import io.github.whyisitworking.bokbok.app.play.PlayerState
import io.github.whyisitworking.bokbok.app.text.sentenceAt
import io.github.whyisitworking.bokbok.app.ui.Corner
import io.github.whyisitworking.bokbok.app.ui.Space

private const val LONGEST_PIECE = 1_000

/**
 * The text while it is not typed in: what has been spoken has the strong colour, and a tap on a sentence jumps there.
 * [asked] counts the plays and jumps: each one makes the page follow the voice again.
 */
@Composable
internal fun ReadingText(
    text: String, sentences: List<IntRange>, player: PlayerState, isBook: Boolean, asked: Int, onJump: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val paragraphs = remember(text, sentences) { paragraphs(text, sentences) }
    val layouts = remember(paragraphs) { mutableMapOf<Int, TextLayoutResult>() }
    val list = rememberLazyListState()
    var follows by remember(text) { mutableStateOf(true) }

    val running = player.phase.isRunning
    val sentence = sentences.getOrNull(player.sentence)
    // The word while it is heard, else the whole sentence that is next.
    val marked = when {
        running -> player.word
        player.phase == Phase.PAUSED || (isBook && player.phase == Phase.READY) -> sentence
        else -> null
    }
    val place = (if (running) player.word?.first ?: sentence?.first else sentence?.first)
        ?.takeIf { it >= 0 && it < text.length }

    LaunchedEffect(asked) { follows = true }
    LaunchedEffect(running) { if (running) follows = true }
    LaunchedEffect(list) { list.interactionSource.interactions.collect { if (it is DragInteraction.Start) follows = false } }
    LaunchedEffect(paragraphs, place) {
        if (place == null || !follows) return@LaunchedEffect
        val index = paragraphs.sentenceAt(place)
        if (list.layoutInfo.visibleItemsInfo.none { it.index == index }) list.scrollToItem(index)
        val info = list.layoutInfo
        val item = info.visibleItemsInfo.firstOrNull { it.index == index } ?: return@LaunchedEffect
        val layout = layouts[index] ?: return@LaunchedEffect
        val at = (place - paragraphs[index].first).coerceIn(0, layout.layoutInput.text.length)
        val line = layout.getLineForOffset(at)
        val middle = item.offset - info.viewportStartOffset + (layout.getLineTop(line) + layout.getLineBottom(line)) / 2
        val height = info.viewportSize.height
        if (middle < height / 4f || middle > height * 3 / 4f) list.animateScrollBy(middle - height / 3f)
    }

    LazyColumn(
        modifier.fillMaxSize(),
        state = list,
        contentPadding = PaddingValues(start = Space.l, top = Space.s, end = Space.l),
    ) {
        items(paragraphs.size) { index ->
            val range = paragraphs[index]
            val start = range.first
            val length = range.last + 1 - start
            val mark = marked?.let { maxOf(it.first - start, 0) until minOf(it.last + 1 - start, length) }
            Paragraph(
                text = text,
                start = start,
                length = length,
                sentences = sentences,
                spoken = (player.spokenUntil - start).coerceIn(0, length),
                mark = mark?.takeUnless { it.isEmpty() },
                isTitle = isBook && index == 0,
                onLayout = { layouts[index] = it },
                onJump = onJump,
            )
        }
    }
}

/**
 * The lines of the text, without their line breaks. A long line is cut where a sentence begins, because all of a piece is
 * laid out again for every word. Nothing else sets the pieces apart, so they read as one paragraph.
 */
private fun paragraphs(text: String, sentences: List<IntRange>): List<IntRange> = buildList {
    var start = 0
    for (line in text.split('\n')) {
        val end = start + line.length
        var from = start
        while (end - from > LONGEST_PIECE) {
            val most = from + LONGEST_PIECE
            // The sentences may still be those of the text before.
            val cut = sentences.getOrNull(sentences.sentenceAt(most))?.first?.takeIf { it > from } ?: most
            add(from until cut)
            from = cut
        }
        add(from until end)
        start = end + 1
    }
}

/** [spoken] and [mark] count from the start of the paragraph, so that only the paragraph with the word changes. */
@Composable
private fun Paragraph(
    text: String, start: Int, length: Int, sentences: List<IntRange>, spoken: Int, mark: IntRange?, isTitle: Boolean,
    onLayout: (TextLayoutResult) -> Unit, onJump: (Int) -> Unit,
) {
    val colors = MaterialTheme.colorScheme
    val words = remember(text, start, length, spoken, mark, colors) {
        buildAnnotatedString {
            append(text.substring(start, start + length))
            if (spoken > 0) addStyle(SpanStyle(color = colors.primary), 0, spoken)
            if (mark != null) addStyle(SpanStyle(color = colors.onPrimaryContainer), mark.first, mark.last + 1)
        }
    }
    var layout by remember(text) { mutableStateOf<TextLayoutResult?>(null) }
    val all by rememberUpdatedState(sentences)
    val jump by rememberUpdatedState(onJump)
    Box(Modifier.fillMaxWidth().then(if (isTitle) Modifier.padding(bottom = Space.l) else Modifier)) {
        Text(
            words,
            Modifier
                .fillMaxWidth()
                .drawBehind { layout?.let { if (mark != null) behind(it, mark, colors.primaryContainer) } }
                .pointerInput(text, start) {
                    detectTapGestures { tap ->
                        val at = layout?.getOffsetForPosition(tap) ?: return@detectTapGestures
                        // Right of the last words of a piece is its end, where the next piece begins.
                        if (all.isNotEmpty()) jump(all.sentenceAt(start + at.coerceAtMost((length - 1).coerceAtLeast(0))))
                    }
                }
                .clearAndSetSemantics {},
            style = if (isTitle) MaterialTheme.typography.titleLarge else MaterialTheme.typography.headlineSmall,
            onTextLayout = {
                layout = it
                onLayout(it)
            },
        )
        layout?.let { Sentences(text, start, length, sentences, it, onJump) }
    }
}

/** For screen readers: one empty box over the lines of each sentence. */
@Composable
private fun Sentences(
    text: String, start: Int, length: Int, sentences: List<IntRange>, layout: TextLayoutResult, onJump: (Int) -> Unit,
) {
    if (sentences.isEmpty()) return
    val label = stringResource(R.string.play_from_here)
    val shown = layout.layoutInput.text.length
    var index = sentences.sentenceAt(start)
    while (index < sentences.size && sentences[index].first < start + length) {
        val from = (sentences[index].first - start).coerceIn(0, minOf(length, shown))
        val to = (sentences[index].last + 1 - start).coerceIn(from, minOf(length, shown))
        val words = text.substring(start + from, start + to).trim()
        if (words.isNotEmpty()) {
            val top = layout.getLineTop(layout.getLineForOffset(from))
            val bottom = layout.getLineBottom(layout.getLineForOffset(to - 1))
            val number = index
            Box(
                Modifier
                    .offset { IntOffset(0, top.toInt()) }
                    .fillMaxWidth()
                    .height(with(LocalDensity.current) { (bottom - top).toDp() })
                    .semantics {
                        contentDescription = words
                        onClick(label) {
                            onJump(number)
                            true
                        }
                    },
            )
        }
        index++
    }
}

/** A rounded ground behind these characters, line by line. */
private fun DrawScope.behind(layout: TextLayoutResult, range: IntRange, color: Color) {
    // The layout may still be the one of the text before.
    val text = layout.layoutInput.text
    var line = -1
    var left = 0f
    var right = 0f
    fun draw() {
        if (line < 0) return
        val top = layout.getLineTop(line)
        val radius = CornerRadius(Corner.small.toPx())
        drawRoundRect(color, Offset(left, top), Size(right - left, layout.getLineBottom(line) - top), radius)
    }
    for (i in range.first..minOf(range.last, text.length - 1)) {
        if (text[i].isWhitespace()) continue
        val box = layout.getBoundingBox(i)
        val its = layout.getLineForOffset(i)
        if (its != line) {
            draw()
            line = its
            left = box.left
            right = box.right
        } else {
            left = minOf(left, box.left)
            right = maxOf(right, box.right)
        }
    }
    draw()
}
