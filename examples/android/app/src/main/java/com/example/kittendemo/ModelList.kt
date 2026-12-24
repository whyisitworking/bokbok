package com.example.kittendemo

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import io.github.whyisitworking.kittenoxide.KittenModel
import io.github.whyisitworking.kittenoxide.download.downloadSize

private class Choice(val model: KittenModel, val name: String, val voices: String)

private val choices = listOf(
    Choice(KittenModel.NANO, "KittenTTS nano", "10 voices"),
    Choice(KittenModel.PICO, "KittenTTS pico", "4 voices"),
    Choice(KittenModel.MINI, "KittenTTS mini", "11 voices, best with Vulkan"),
    Choice(KittenModel.KOKORO, "Kokoro", "28 voices, best with Vulkan"),
)

/** The models there are, and how far the chosen one is. */
@Composable
fun ModelList(model: SpeechModel) {
    Column(Modifier.selectableGroup()) {
        for (choice in choices) ModelRow(model, choice)
    }
    val size = model.model?.downloadSize ?: 0
    fun again() { model.model?.let(model::choose) }
    when (val state = model.state) {
        State.NoModel -> Text("Choosing a model downloads it once, from Hugging Face. After that, it works offline.")
        State.Downloading -> {
            val progress = model.progress
            Text("Downloading: ${megabytes(progress?.received ?: 0)} of ${megabytes(size)}. Keep the app open.")
            LinearProgressIndicator(progress = { progress?.fraction ?: 0f }, modifier = Modifier.fillMaxWidth())
            WideButton("Cancel", model::cancelDownload) // what has arrived is kept
        }
        is State.Failed -> {
            ErrorText(state.message)
            WideButton("Retry", ::again)
        }
        is State.Damaged -> {
            ErrorText(state.message)
            WideButton("Download again (${megabytes(size)})", ::again)
        }
        State.Opening -> {
            Text("Opening the voices")
            LinearProgressIndicator(Modifier.fillMaxWidth())
        }
        State.Ready -> Unit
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
        ).padding(vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        RadioButton(isSelected, onClick = null, Modifier.padding(end = 12.dp), enabled = model.canChooseModel)
        Column(Modifier.weight(1f)) {
            Text(choice.name)
            Text(choice.voices, style = MaterialTheme.typography.bodySmall)
        }
        val size = megabytes(choice.model.downloadSize)
        Text(
            if (choice.model in model.downloaded) "Downloaded" else "Download $size",
            style = MaterialTheme.typography.bodySmall,
        )
    }
}

private fun megabytes(bytes: Long) = "%.0f MB".format(bytes / 1e6)

@Composable
private fun WideButton(label: String, onClick: () -> Unit) {
    Button(onClick, Modifier.fillMaxWidth()) { Text(label) }
}
