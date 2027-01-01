package io.github.whyisitworking.bokbok.app.ui.sheets

import android.content.res.Configuration
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.tooling.preview.Preview
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.data.ChapterInfo
import io.github.whyisitworking.bokbok.app.play.Sleep
import io.github.whyisitworking.bokbok.app.text.estimatedSeconds
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.parts.BottomSheet
import io.github.whyisitworking.bokbok.app.ui.parts.ListRow
import kotlin.math.roundToInt

@Composable
fun SleepSheet(sleep: Sleep, onChoose: (Sleep) -> Unit, onClose: () -> Unit) {
    // A running timer only knows what is left: the check is on the shortest choice that holds it.
    val chosen = when {
        sleep !is Sleep.Minutes -> sleep
        sleep.left <= 15 -> Sleep.Minutes(15)
        else -> Sleep.Minutes(30)
    }
    val choices = listOf(
        Sleep.Off to R.string.off,
        Sleep.Minutes(15) to R.string.minutes_15,
        Sleep.Minutes(30) to R.string.minutes_30,
        Sleep.EndOfChapter to R.string.end_of_chapter,
    )
    BottomSheet(stringResource(R.string.sleep_timer), onClose) {
        Column {
            choices.forEach { (choice, name) ->
                val isChosen = choice == chosen
                ListRow(
                    stringResource(name),
                    lead = if (isChosen) R.drawable.ic_check else 0,
                    onClick = { onChoose(choice) },
                    modifier = Modifier.semantics { selected = isChosen },
                )
            }
        }
    }
}

@Composable
fun ChaptersSheet(chapters: List<ChapterInfo>, chapter: Int, speed: Float, onChoose: (Int) -> Unit, onClose: () -> Unit) {
    val open = remember { BringIntoViewRequester() }
    var isPlaced by remember { mutableStateOf(false) }
    // Once: a chapter that ends while the list is read must not move it.
    LaunchedEffect(isPlaced) { if (isPlaced) open.bringIntoView() }
    BottomSheet(stringResource(R.string.chapters), onClose) {
        Column {
            chapters.forEachIndexed { index, info ->
                val isOpen = index == chapter
                val minutes = (estimatedSeconds(info.characters, speed) / 60.0).roundToInt().coerceAtLeast(1)
                ListRow(
                    info.title,
                    lead = if (isOpen) R.drawable.ic_graphic_eq else 0,
                    onClick = { onChoose(index) },
                    end = {
                        Text(
                            stringResource(R.string.min_short, minutes),
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    },
                    modifier = if (isOpen) {
                        Modifier
                            .bringIntoViewRequester(open)
                            .onGloballyPositioned { isPlaced = true }
                            .semantics { selected = true }
                    } else {
                        Modifier
                    },
                )
            }
        }
    }
}

@Preview(name = "Light")
@Preview(name = "Dark", uiMode = Configuration.UI_MODE_NIGHT_YES)
internal annotation class SheetPreviews

@SheetPreviews
@Composable
private fun SleepPreview() = BokbokTheme { SleepSheet(Sleep.Off, {}, {}) }

@SheetPreviews
@Composable
private fun ChaptersPreview() = BokbokTheme {
    val chapters = listOf(
        ChapterInfo("Down the Rabbit-Hole", 10_800),
        ChapterInfo("The Pool of Tears", 9_900),
        ChapterInfo("A Caucus-Race and a Long Tale", 8_100),
    )
    ChaptersSheet(chapters, 0, 1f, {}, {})
}
