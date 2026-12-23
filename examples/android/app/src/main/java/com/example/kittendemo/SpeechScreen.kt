package com.example.kittendemo

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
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
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt
import kotlin.time.Duration
import kotlin.time.DurationUnit

@Composable
fun KittenTheme(content: @Composable () -> Unit) {
    MaterialTheme(if (isSystemInDarkTheme()) darkColorScheme() else lightColorScheme(), content = content)
}

private val Backend.label get() = if (this == Backend.CPU) "CPU" else "Vulkan"

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SpeechScreen(model: SpeechModel) {
    val focus = LocalFocusManager.current
    var showsLicences by remember { mutableStateOf(false) }
    val request = model.request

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
                    checked = request.fast,
                    onCheckedChange = { model.request = request.copy(fast = it) },
                    modifier = Modifier.semantics { contentDescription = "Fast mode" },
                )
            }
            SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
                Backend.entries.forEachIndexed { index, backend ->
                    SegmentedButton(
                        selected = model.backend == backend,
                        onClick = { model.choose(backend) },
                        shape = SegmentedButtonDefaults.itemShape(index, Backend.entries.size),
                        enabled = !model.isSpeaking,
                    ) { Text(backend.label) }
                }
            }
            Button(
                onClick = {
                    focus.clearFocus()
                    if (model.isSpeaking) model.stop() else model.speak()
                },
                enabled = model.isSpeaking || model.canSpeak,
                modifier = Modifier.fillMaxWidth(),
            ) { Text(if (model.isSpeaking) "Stop" else "Speak") }
            model.message?.let { Text(it, color = MaterialTheme.colorScheme.error) }
            if (model.timings.isNotEmpty()) TimingTable(model.timings)
        }
    }
    if (showsLicences) Licences { showsLicences = false }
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

/** The backends side by side, for the same text and settings. */
@Composable
private fun TimingTable(timings: Map<Backend, Timing>) {
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            TimingRow("", Backend.entries.map { it.label })
            fun row(value: (Timing) -> String) = Backend.entries.map { timings[it]?.let(value) ?: "–" }
            TimingRow("Speech", row { "%.2f s".format(it.audio.toDouble(DurationUnit.SECONDS)) })
            TimingRow("Computing", row { it.computing.milliseconds() })
            TimingRow("First audio after", row { it.firstAudio.milliseconds() })
            TimingRow("Faster than real time", row { "%.1f×".format(it.timesRealTime) })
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
    val assets = LocalContext.current.assets
    val names = remember { assets.list("licences").orEmpty().sorted() }
    var shown by remember { mutableStateOf<String?>(null) }
    AlertDialog(
        onDismissRequest = onClose,
        title = { Text(shown?.substringBeforeLast('.') ?: "Licences") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                val name = shown
                if (name == null) {
                    for (file in names) TextButton(onClick = { shown = file }) { Text(file.substringBeforeLast('.')) }
                } else {
                    val text = remember(name) { assets.open("licences/$name").bufferedReader().use { it.readText() } }
                    Text(text, style = MaterialTheme.typography.bodySmall)
                }
            }
        },
        confirmButton = { TextButton(onClick = onClose) { Text("Close") } },
        dismissButton = { if (shown != null) TextButton(onClick = { shown = null }) { Text("Back") } },
    )
}
