package com.example.kittendemo

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuAnchorType
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import io.github.whyisitworking.kittenoxide.Accelerator
import io.github.whyisitworking.kittenoxide.KittenTts
import io.github.whyisitworking.kittenoxide.SpeechResult
import io.github.whyisitworking.kittenoxide.download.downloadSize
import kotlin.math.roundToInt
import kotlin.time.Duration
import kotlin.time.DurationUnit

@Composable
fun KittenTheme(content: @Composable () -> Unit) {
    MaterialTheme(if (isSystemInDarkTheme()) darkColorScheme() else lightColorScheme(), content = content)
}

private val Accelerator.label get() = if (this == Accelerator.CPU) "CPU" else "Vulkan"

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SpeechScreen(model: SpeechModel) {
    var showsLicences by rememberSaveable { mutableStateOf(false) }

    Scaffold(topBar = {
        TopAppBar(
            title = { Text("Kitten") },
            actions = { TextButton(onClick = { showsLicences = true }) { Text("Licences") } },
        )
    }) { padding ->
        Column(
            Modifier.padding(padding).imePadding().verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            if (model.state == State.Ready) Speech(model) else Setup(model)
        }
    }
    if (showsLicences) Licences { showsLicences = false }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun Speech(model: SpeechModel) {
    val keyboard = LocalSoftwareKeyboardController.current
    val request = model.request
    OutlinedTextField(
        value = request.text,
        onValueChange = { model.request = request.copy(text = it) },
        label = { Text("Something to say") },
        modifier = Modifier.fillMaxWidth().heightIn(max = 200.dp),
        minLines = 3,
    )
    VoicePicker(model.voices, request.voice) { model.request = request.copy(voice = it) }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text("Speed")
        Slider(
            value = request.speed,
            onValueChange = { model.request = request.copy(speed = (it * 10).roundToInt() / 10f) },
            valueRange = 0.5f..2f,
            steps = 14,
            modifier = Modifier.weight(1f).padding(horizontal = 16.dp).semantics { contentDescription = "Speed" },
        )
        Text("%.1f×".format(request.speed))
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text("Fast mode")
            Text("Tiny differences in the sound", style = MaterialTheme.typography.bodySmall)
        }
        Switch(
            checked = model.isFast,
            onCheckedChange = model::chooseFast,
            enabled = model.canChoose,
            modifier = Modifier.semantics { contentDescription = "Fast mode" },
        )
    }
    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
        Accelerator.entries.forEachIndexed { index, accelerator ->
            SegmentedButton(
                selected = model.accelerator == accelerator,
                onClick = { model.choose(accelerator) },
                shape = SegmentedButtonDefaults.itemShape(index, Accelerator.entries.size),
                enabled = model.canChoose,
            ) { Text(accelerator.label) }
        }
    }
    Button(
        onClick = {
            keyboard?.hide() // not by clearing the focus: Android 8 would give it back, and open the keyboard
            if (model.isSpeaking) model.stop() else model.speak()
        },
        enabled = model.isSpeaking || model.canSpeak,
        modifier = Modifier.fillMaxWidth(),
    ) { Text(if (model.isSpeaking) "Stop" else "Speak") }
    model.spoken?.let { (text, word) -> Highlighted(text, word.source) }
    model.gpuProblem?.let { ErrorText(it) }
    model.error?.let { ErrorText(it) }
    if (model.timings.isNotEmpty()) TimingTable(model.timings)
}

/** Everything before the first word: the download, and opening the model. */
@Composable
private fun Setup(model: SpeechModel) {
    val size = megabytes(model.nano.downloadSize)
    when (val state = model.state) {
        State.NotDownloaded -> {
            WideButton("Download ($size)", model::download)
            Text("The voices are downloaded once, from Hugging Face. After that, the app works offline.")
        }
        State.Downloading -> {
            val progress = model.progress
            Text("Downloading")
            LinearProgressIndicator(progress = { progress?.fraction ?: 0f }, modifier = Modifier.fillMaxWidth())
            Text("${megabytes(progress?.received ?: 0)} of $size")
            WideButton("Cancel", model::cancelDownload)
            Text("Keep the app open. What has arrived is kept if you cancel.")
        }
        is State.Failed -> {
            ErrorText(state.message)
            WideButton("Retry", model::download)
        }
        is State.Damaged -> {
            ErrorText(state.message)
            WideButton("Download again ($size)", model::download)
        }
        State.Loading -> {
            Text("Opening the voices")
            LinearProgressIndicator(Modifier.fillMaxWidth())
        }
        State.Ready -> Unit
    }
}

private fun megabytes(bytes: Long) = "%d MB".format(bytes / 1_000_000)

@Composable
private fun WideButton(label: String, onClick: () -> Unit) {
    Button(onClick, Modifier.fillMaxWidth()) { Text(label) }
}

@Composable
private fun ErrorText(message: String) {
    Text(message, color = MaterialTheme.colorScheme.error)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun VoicePicker(voices: List<String>, selected: String, onSelect: (String) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    fun title(voice: String) = voice.replaceFirstChar { it.uppercase() }
    ExposedDropdownMenuBox(expanded, onExpandedChange = { expanded = it }) {
        OutlinedTextField(
            value = title(selected),
            onValueChange = {},
            readOnly = true,
            label = { Text("Voice") },
            trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded) },
            modifier = Modifier.menuAnchor(ExposedDropdownMenuAnchorType.PrimaryNotEditable).fillMaxWidth(),
        )
        ExposedDropdownMenu(expanded, onDismissRequest = { expanded = false }) {
            for (voice in voices) {
                DropdownMenuItem(text = { Text(title(voice)) }, onClick = {
                    onSelect(voice)
                    expanded = false
                })
            }
        }
    }
}

/** The text with the word that is heard at the moment. */
@Composable
private fun Highlighted(text: String, word: IntRange) {
    val style = SpanStyle(MaterialTheme.colorScheme.onPrimary, background = MaterialTheme.colorScheme.primary)
    Text(buildAnnotatedString {
        append(text)
        addStyle(style, word.first, word.last + 1)
    })
}

/** The accelerators side by side, for the same text and settings. */
@Composable
private fun TimingTable(timings: Map<Accelerator, SpeechResult>) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            TimingRow("", Accelerator.entries.map { it.label })
            fun row(value: (SpeechResult) -> String) = Accelerator.entries.map { timings[it]?.let(value) ?: "–" }
            TimingRow("Speech", row { "%.2f s".format(it.audio.toDouble(DurationUnit.SECONDS)) })
            TimingRow("Computing", row { it.computing.milliseconds() })
            TimingRow("First audio after", row { it.firstAudio.milliseconds() })
            TimingRow("Faster than real time", row { "%.1f×".format(it.audio / it.computing) })
            Text("nano on two threads", style = MaterialTheme.typography.bodySmall)
        }
    }
}

private fun Duration.milliseconds() = "%,d ms".format(inWholeMilliseconds)

@Composable
private fun TimingRow(name: String, values: List<String>) {
    Row {
        Text(name, Modifier.weight(1.6f))
        for (value in values) Text(value, Modifier.weight(1f), textAlign = TextAlign.End)
    }
}

@Composable
private fun Licences(onClose: () -> Unit) {
    val context = LocalContext.current
    // In parts, because the text is too long to lay out at once.
    val paragraphs = remember { KittenTts.licences(context).split("\n\n") }
    AlertDialog(
        onDismissRequest = onClose,
        title = { Text("Licences") },
        text = {
            LazyColumn(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                items(paragraphs) { Text(it, style = MaterialTheme.typography.bodySmall) }
            }
        },
        confirmButton = { TextButton(onClick = onClose) { Text("Close") } },
    )
}
