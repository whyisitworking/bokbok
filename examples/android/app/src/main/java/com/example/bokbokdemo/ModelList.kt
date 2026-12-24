package com.example.bokbokdemo

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.download.downloadSize

private class Choice(val model: BokbokModel, val name: String, val voices: Int)

private val choices = listOf(
    Choice(BokbokModel.NANO, "KittenTTS nano", 10),
    Choice(BokbokModel.PICO, "KittenTTS pico", 4),
    Choice(BokbokModel.MINI, "KittenTTS mini", 11),
    Choice(BokbokModel.KOKORO, "Kokoro", 28),
)

/** The models there are. The chosen one shows in its own row how far it is. */
@Composable
fun ModelList(model: SpeechModel) {
    Section("Model") {
        Column(Modifier.selectableGroup()) {
            choices.forEachIndexed { index, choice ->
                if (index > 0) RowDivider()
                ModelRow(model, choice)
            }
        }
        if (model.state == State.NoModel) {
            RowDivider()
            Caption(
                "Choosing a model downloads it once, from Hugging Face. After that, it works offline.",
                Modifier.padding(16.dp),
            )
        }
    }
}

@Composable
private fun ModelRow(model: SpeechModel, choice: Choice) {
    val isChosen = choice.model == model.model
    val state = if (isChosen) model.state else null
    val size = megabytes(choice.model.downloadSize)
    val progress = model.progress
    Column(
        Modifier.fillMaxWidth().selectable(
            isChosen,
            enabled = model.canChooseModel,
            role = Role.RadioButton,
            onClick = { model.choose(choice.model) }, // after an error, this tries again
        ).padding(horizontal = 16.dp, vertical = 9.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(choice.name, fontWeight = if (isChosen) FontWeight.SemiBold else null)
                when (state) {
                    State.Downloading -> Caption("${megabytes(progress?.received ?: 0)} of $size")
                    State.Opening -> Caption("Opening the voices")
                    is State.Failed -> ErrorText(state.message)
                    is State.Damaged -> ErrorText(state.message)
                    else -> Caption("${choice.voices} voices, $size")
                }
            }
            val primary = MaterialTheme.colorScheme.primary
            when {
                // The row says already that it is selected.
                state == State.Ready ->
                    Text("✓", Modifier.clearAndSetSemantics {}, primary, style = MaterialTheme.typography.titleLarge)
                state == State.Opening -> CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
                // What has arrived is kept.
                state == State.Downloading -> TextButton(
                    model::cancelDownload,
                    Modifier.height(40.dp),
                    contentPadding = PaddingValues(start = 16.dp),
                ) { Text("Cancel") }
                state is State.Failed -> Label("Retry")
                choice.model !in model.downloaded -> Label("Download")
            }
        }
        if (state == State.Downloading) {
            LinearProgressIndicator(
                progress = { progress?.fraction ?: 0f },
                modifier = Modifier.fillMaxWidth().padding(top = 8.dp, bottom = 3.dp),
                trackColor = MaterialTheme.colorScheme.surfaceContainerHighest,
                gapSize = 0.dp,
                drawStopIndicator = {},
            )
        }
    }
}

@Composable
private fun Label(text: String) {
    Text(
        text,
        Modifier.padding(start = 16.dp),
        color = MaterialTheme.colorScheme.primary,
        style = MaterialTheme.typography.labelLarge,
    )
}

private fun megabytes(bytes: Long) = "%.0f MB".format(bytes / 1e6)
