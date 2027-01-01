package io.github.whyisitworking.bokbok.app.ui.recent

import android.content.res.Configuration
import android.content.res.Resources
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalResources
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.tooling.preview.Preview
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.data.Item
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.parts.IconAction
import io.github.whyisitworking.bokbok.app.ui.parts.LinkButton
import io.github.whyisitworking.bokbok.app.ui.parts.ListRow
import io.github.whyisitworking.bokbok.app.ui.parts.NoticeCard
import io.github.whyisitworking.bokbok.app.ui.parts.PageHeader
import io.github.whyisitworking.bokbok.app.ui.parts.inWords
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.temporal.ChronoUnit
import java.util.Locale
import kotlin.time.Duration.Companion.seconds

@Composable
fun RecentScreen(
    items: List<Item>,
    playing: Long?,
    removed: Item?,
    now: Long,
    onOpen: (Long) -> Unit,
    onRemove: (Item) -> Unit,
    onUndo: () -> Unit,
    onNew: () -> Unit,
    onBack: () -> Unit,
) {
    val resources = LocalResources.current
    FixedScreen(
        stringResource(R.string.recent),
        onBack,
        actions = { IconAction(R.drawable.ic_add, stringResource(R.string.new_text), onNew, atEnd = true) },
    ) {
        if (items.isEmpty()) {
            Column(
                Modifier.weight(1f).fillMaxWidth().padding(horizontal = Space.l),
                verticalArrangement = Arrangement.spacedBy(Space.l, Alignment.CenterVertically),
            ) {
                Text(stringResource(R.string.recent_empty), style = MaterialTheme.typography.titleLarge)
                Text(
                    stringResource(R.string.recent_empty_line),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        } else {
            LazyColumn(
                Modifier.weight(1f).fillMaxWidth(),
                contentPadding = PaddingValues(start = Space.l, top = Space.s, end = Space.l, bottom = Space.xl),
            ) {
                items(items, key = { it.id }) { item ->
                    val isPlaying = item.id == playing
                    ListRow(
                        title = item.title,
                        line = recentLine(resources, item, isPlaying, now),
                        lead = when {
                            isPlaying -> R.drawable.ic_graphic_eq
                            item.isBook -> R.drawable.ic_toc
                            else -> R.drawable.ic_notes
                        },
                        onClick = { onOpen(item.id) },
                        end = {
                            IconAction(R.drawable.ic_delete, stringResource(R.string.remove, item.title), { onRemove(item) }, atEnd = true)
                        },
                    )
                }
            }
        }
        if (removed != null) {
            NoticeCard(
                stringResource(R.string.removed, removed.title),
                action = { LinkButton(stringResource(R.string.undo), onUndo) },
                modifier = Modifier.padding(start = Space.l, end = Space.l, bottom = Space.xl),
            )
        }
    }
}

/** "Today, 8 seconds", "Yesterday, 40 seconds", "3 January, chapter 2", "Playing, chapter 1". */
fun recentLine(resources: Resources, item: Item, isPlaying: Boolean, now: Long): String {
    val what = if (item.isBook) resources.getString(R.string.recent_chapter, item.chapter + 1)
    else inWords(resources, item.seconds.seconds)
    if (isPlaying) return resources.getString(R.string.recent_playing, what)
    val zone = ZoneId.systemDefault()
    val day = when (daysAgo(item.usedAt, now, zone)) {
        0 -> resources.getString(R.string.today)
        1 -> resources.getString(R.string.yesterday)
        // The app's words are English, whatever the phone is set to.
        else -> DateTimeFormatter.ofPattern("d MMMM", Locale.US).format(Instant.ofEpochMilli(item.usedAt).atZone(zone))
    }
    return resources.getString(R.string.recent_line, day, what)
}

/** Pure: 0 today, 1 yesterday, else more. */
fun daysAgo(then: Long, now: Long, zone: ZoneId): Int {
    fun day(time: Long) = Instant.ofEpochMilli(time).atZone(zone).toLocalDate()
    return ChronoUnit.DAYS.between(day(then), day(now)).toInt()
}

/** Like Screen, but the content does not scroll: for lazy lists and for words in the middle. */
@Composable
internal fun FixedScreen(
    title: String,
    onBack: () -> Unit,
    actions: @Composable RowScope.() -> Unit = {},
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(
        Modifier.fillMaxSize(),
        color = MaterialTheme.colorScheme.surface,
        contentColor = MaterialTheme.colorScheme.onSurface,
    ) {
        Column(Modifier.safeDrawingPadding(), horizontalAlignment = Alignment.CenterHorizontally) {
            Column(Modifier.widthIn(max = Size.content).fillMaxSize()) {
                PageHeader(title, onBack, actions = actions)
                content()
            }
        }
    }
}

@Preview(name = "Light")
@Preview(name = "Dark", uiMode = Configuration.UI_MODE_NIGHT_YES)
internal annotation class LightAndDark

private const val PREVIEW_NOW = 1_798_804_800_000L // noon UTC on 1 January 2027
private const val PREVIEW_DAY = 86_400_000L

private val previewItems = listOf(
    Item(1, true, "Alice in Wonderland", PREVIEW_NOW, chapter = 0),
    Item(2, false, "Welcome back to the channel", PREVIEW_NOW, seconds = 8),
    Item(3, false, "Dear all, the meeting moves", PREVIEW_NOW - PREVIEW_DAY, seconds = 40),
    Item(4, true, "The Wind in the Willows", PREVIEW_NOW - 9 * PREVIEW_DAY, chapter = 1),
)

@Composable
private fun RecentPreview(items: List<Item>, removed: Item?) = BokbokTheme {
    RecentScreen(items, playing = 1, removed, PREVIEW_NOW, {}, {}, {}, {}, {})
}

@LightAndDark
@Composable
private fun ListPreview() = RecentPreview(previewItems, null)

@LightAndDark
@Composable
private fun RemovedPreview() = RecentPreview(previewItems.filter { it.id != 2L }, previewItems[1])

@LightAndDark
@Composable
private fun EmptyPreview() = RecentPreview(emptyList(), null)
