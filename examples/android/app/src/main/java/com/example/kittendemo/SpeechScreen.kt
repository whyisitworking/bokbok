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
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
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
            ModelList(model)
            Speech(model)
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
        enabled = model.isReady,
    )
    VoicePicker(model.voices, request.voice, model.isReady) { model.request = request.copy(voice = it) }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text("Speed")
        Slider(
            value = request.speed,
            onValueChange = { model.request = request.copy(speed = (it * 10).roundToInt() / 10f) },
            valueRange = 0.7f..2f,
            steps = 12,
            enabled = model.isReady,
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
            enabled = model.canChooseOptions,
            modifier = Modifier.semantics { contentDescription = "Fast mode" },
        )
    }
    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
        Accelerator.entries.forEachIndexed { index, accelerator ->
            SegmentedButton(
                selected = model.accelerator == accelerator,
                onClick = { model.choose(accelerator) },
                shape = SegmentedButtonDefaults.itemShape(index, Accelerator.entries.size),
                enabled = model.canChooseOptions,
            ) { Text(accelerator.label) }
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(
            onClick = {
                keyboard?.hide() // not by clearing the focus: Android 8 would give it back, and open the keyboard
                if (model.isSpeaking) model.stop() else model.speak()
            },
            enabled = model.isSpeaking || model.canSpeak,
            modifier = Modifier.weight(1f),
        ) { Text(if (model.isSpeaking) "Stop" else "Speak") }
        if (model.isSpeaking) {
            OutlinedButton(
                onClick = { if (model.isPaused) model.resume() else model.pause() },
                modifier = Modifier.weight(1f),
            ) { Text(if (model.isPaused) "Resume" else "Pause") }
        }
    }
    model.spoken?.let { (text, word) -> Highlighted(text, word.source) }
    model.gpuProblem?.let { ErrorText(it) }
    model.error?.let { ErrorText(it) }
    if (model.timings.isNotEmpty()) TimingTable(model.timings, model.model?.name.orEmpty().lowercase())
}

@Composable
fun ErrorText(message: String) {
    Text(message, color = MaterialTheme.colorScheme.error)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun VoicePicker(voices: List<String>, selected: String, isEnabled: Boolean, onSelect: (String) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    // Kokoro's are codes, such as af_heart.
    fun title(voice: String) = if ('_' in voice) voice else voice.replaceFirstChar { it.uppercase() }
    ExposedDropdownMenuBox(expanded, onExpandedChange = { expanded = it && isEnabled }) {
        OutlinedTextField(
            value = title(selected),
            onValueChange = {},
            readOnly = true,
            enabled = isEnabled,
            label = { Text("Voice") },
            trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded) },
            modifier = Modifier.menuAnchor(ExposedDropdownMenuAnchorType.PrimaryNotEditable, isEnabled).fillMaxWidth(),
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
private fun TimingTable(timings: Map<Accelerator, SpeechResult>, model: String) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            TimingRow("", Accelerator.entries.map { it.label })
            fun row(value: (SpeechResult) -> String) = Accelerator.entries.map { timings[it]?.let(value) ?: "–" }
            TimingRow("Speech", row { "%.2f s".format(it.audio.toDouble(DurationUnit.SECONDS)) })
            TimingRow("Computing", row { it.computing.milliseconds() })
            TimingRow("First audio after", row { it.firstAudio.milliseconds() })
            TimingRow("Faster than real time", row { "%.1f×".format(it.audio / it.computing) })
            Text("$model on two threads", style = MaterialTheme.typography.bodySmall)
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
