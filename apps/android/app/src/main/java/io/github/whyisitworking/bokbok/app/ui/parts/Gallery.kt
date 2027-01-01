package io.github.whyisitworking.bokbok.app.ui.parts

import android.content.res.Configuration
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalResources
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.tooling.preview.Preview
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds

@Preview(name = "Light", widthDp = 390, heightDp = 2200)
@Composable
private fun LightGallery() = Gallery()

@Preview(name = "Dark", widthDp = 390, heightDp = 2200, uiMode = Configuration.UI_MODE_NIGHT_YES)
@Composable
private fun DarkGallery() = Gallery()

/** Every part once, with the words of the board. Names of voices and books are examples. */
@Composable
private fun Gallery() = BokbokTheme {
    Surface(color = MaterialTheme.colorScheme.surface, contentColor = MaterialTheme.colorScheme.onSurface) {
        Column(
            Modifier.verticalScroll(rememberScrollState()).padding(Space.l),
            verticalArrangement = Arrangement.spacedBy(Space.l),
        ) {
            PageHeader(
                "Alice in Wonderland",
                onBack = {},
                line = stringResource(R.string.chapter_of, 1, 12),
                actions = { IconAction(R.drawable.ic_toc, stringResource(R.string.chapters), {}, atEnd = true) },
            )
            Row(horizontalArrangement = Arrangement.spacedBy(Space.s)) {
                MainButton(stringResource(R.string.paste), {}, R.drawable.ic_content_paste, modifier = Modifier.weight(1f))
                SoftButton(stringResource(R.string.open_file), {}, R.drawable.ic_folder_open, modifier = Modifier.weight(1f))
            }
            SmallButton("Otis · Kitten", {})
            LinkButton(stringResource(R.string.undo), {})
            Row(horizontalArrangement = Arrangement.spacedBy(Space.l)) {
                IconAction(R.drawable.ic_replay_10, stringResource(R.string.back_10), {}, enabled = false)
                RoundAction(R.drawable.ic_play_arrow, stringResource(R.string.play), {})
                RoundAction(R.drawable.ic_mic, stringResource(R.string.record), {}, enabled = false)
            }
            Column {
                ListRow(
                    "Otis",
                    lead = R.drawable.ic_check,
                    onClick = {},
                    end = { IconAction(R.drawable.ic_play_arrow, stringResource(R.string.hear, "Otis"), {}, atEnd = true) },
                )
                ListRow("Eleanor", lead = 0, onClick = {})
                SwitchRow(stringResource(R.string.captions), stringResource(R.string.captions_line), true, {})
                SwitchRow(stringResource(R.string.fast_mode), stringResource(R.string.fast_mode_line), false, {})
            }
            Tabs(listOf("Kitten", "Kokoro", "Chatterbox"), "Kitten", { it }, {})
            NameField(stringResource(R.string.name), stringResource(R.string.own_default_name), {})
            TextArea(stringResource(R.string.what_happened), "It says “lead” like the metal.", {})
            TickBox(stringResource(R.string.own_consent), true, {})
            ValueSlider(stringResource(R.string.speed), 1.2f, 0.7f..2f, 0.1f, stringResource(R.string.speed_value, speedText(1.2f)), {})
            ProgressLine(0.39f)
            PlaceBar(0.06f, stringResource(R.string.place_spoken, clock(42.seconds), clock(722.seconds)), true, {}, {})
            NoticeCard(
                stringResource(R.string.download_progress, "Kokoro", 142, 364),
                fraction = 0.39f,
                action = { IconAction(R.drawable.ic_close, stringResource(R.string.cancel_download), {}, atEnd = true) },
            )
            Text(
                stringResource(R.string.made_in, inWords(LocalResources.current, 3.minutes), computing(1400.milliseconds)),
                style = MaterialTheme.typography.bodyMedium,
            )
            Box(Modifier.height(Size.content)) {
                Screen(
                    stringResource(R.string.settings),
                    onBack = {},
                    bottom = { SoftButton(stringResource(R.string.defaults), {}) },
                    content = { ListRow(stringResource(R.string.about), stringResource(R.string.about_line), R.drawable.ic_info, {}) },
                )
            }
            BottomSheet(
                stringResource(R.string.speed),
                onClose = {},
                beside = { Text(stringResource(R.string.speed_value, speedText(1.2f)), style = MaterialTheme.typography.titleLarge) },
            ) {
                Text(stringResource(R.string.kitten_line), style = MaterialTheme.typography.bodyMedium)
            }
        }
    }
}
