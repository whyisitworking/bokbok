package com.example.bokbokdemo

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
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

/** The models there are, and how far the chosen one is. */
@Composable
fun ModelList(model: SpeechModel) {
    Section("Model") {
        Column(Modifier.selectableGroup()) {
            choices.forEachIndexed { index, choice ->
                if (index > 0) RowDivider()
                ModelRow(model, choice)
            }
        }
        if (model.state != State.Ready) {
            RowDivider()
            Progress(model)
        }
    }
}

@Composable
private fun ColumnScope.Progress(model: SpeechModel) {
    val size = megabytes(model.model?.downloadSize ?: 0)
    fun again() { model.model?.let(model::choose) }
    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        when (val state = model.state) {
            State.NoModel -> Caption("Choosing a model downloads it once, from Hugging Face. After that, it works offline.")
            State.Downloading -> {
                val progress = model.progress
                LinearProgressIndicator(progress = { progress?.fraction ?: 0f }, modifier = Modifier.fillMaxWidth())
                Caption("${megabytes(progress?.received ?: 0)} of $size. Keep the app open.")
            }
            State.Opening -> {
                LinearProgressIndicator(Modifier.fillMaxWidth())
                Caption("Opening the voices")
            }
            is State.Failed -> ErrorText(state.message)
            is State.Damaged -> ErrorText(state.message)
            State.Ready -> Unit
        }
    }
    val button = Modifier.align(Alignment.CenterHorizontally).padding(bottom = 8.dp)
    when (model.state) {
        State.Downloading -> TextButton(model::cancelDownload, button) { Text("Cancel") } // what has arrived is kept
        is State.Failed -> TextButton(::again, button) { Text("Retry") }
        is State.Damaged -> TextButton(::again, button) { Text("Download again ($size)") }
        else -> Unit
    }
}

@Composable
private fun ModelRow(model: SpeechModel, choice: Choice) {
    val isSelected = choice.model == model.model
    Row(
        Modifier.fillMaxWidth().selectable(
            isSelected,
            enabled = model.canChooseModel,
            role = Role.RadioButton,
            onClick = { model.choose(choice.model) },
        ).padding(horizontal = 16.dp, vertical = 9.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f)) {
            Text(choice.name, fontWeight = if (isSelected) FontWeight.SemiBold else null)
            Caption("${choice.voices} voices, ${megabytes(choice.model.downloadSize)}")
        }
        val primary = MaterialTheme.colorScheme.primary
        if (isSelected) {
            // The row says already that it is selected.
            Text("✓", Modifier.clearAndSetSemantics {}, primary, style = MaterialTheme.typography.titleLarge)
        } else if (choice.model !in model.downloaded) {
            Text("Download", color = primary, style = MaterialTheme.typography.labelLarge)
        }
    }
}

private fun megabytes(bytes: Long) = "%.0f MB".format(bytes / 1e6)
