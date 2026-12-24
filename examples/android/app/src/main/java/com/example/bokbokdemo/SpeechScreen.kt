package com.example.bokbokdemo

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import io.github.whyisitworking.bokbok.Accelerator
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.SpeechResult
import kotlin.math.roundToInt
import kotlin.time.DurationUnit

private val Accelerator.label get() = if (this == Accelerator.CPU) "CPU" else "GPU"

@Composable
fun SpeechScreen(model: SpeechModel) {
    var showsLicences by rememberSaveable { mutableStateOf(false) }

    Scaffold(Modifier.imePadding(), bottomBar = { SpeakButtons(model) }) { padding ->
        Column(
            Modifier.padding(padding).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(18.dp),
        ) {
            Row(Modifier.padding(start = 16.dp, top = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "Bokbok",
                    Modifier.weight(1f),
                    style = MaterialTheme.typography.headlineLarge,
                    fontWeight = FontWeight.Bold,
                )
                TextButton(onClick = { showsLicences = true }) { Text("Licences") }
            }
            ModelList(model)
            SpeechText(model)
            model.gpuProblem?.let { ErrorText(it, Modifier.padding(horizontal = 16.dp)) }
            model.error?.let { ErrorText(it, Modifier.padding(horizontal = 16.dp)) }
            Column {
                SlidingTimings(model.timings)
                Options(model)
            }
        }
    }
    if (showsLicences) Licences { showsLicences = false }
}

/** The text to edit, and while it is spoken, the same text with the word that is heard. */
@Composable
private fun SpeechText(model: SpeechModel) {
    val colors = MaterialTheme.colorScheme
    val style = MaterialTheme.typography.titleLarge.copy(
        color = if (model.isReady) colors.onSurface else colors.outline,
        fontWeight = FontWeight.Normal,
    )
    Section("Text") {
        val spoken = model.spoken
        if (spoken != null) {
            val (text, word) = spoken
            val heard = SpanStyle(colors.onPrimary, background = colors.primary)
            val highlighted = buildAnnotatedString {
                append(text)
                addStyle(heard, word.source.first, word.source.last + 1)
            }
            Text(highlighted, Modifier.fillMaxWidth().heightIn(min = 104.dp).padding(16.dp), style = style)
        } else {
            BasicTextField(
                value = model.request.text,
                onValueChange = { model.request = model.request.copy(text = it) },
                modifier = Modifier.fillMaxWidth().heightIn(min = 104.dp, max = 220.dp).padding(16.dp)
                    .semantics { contentDescription = "Something to say" },
                enabled = model.isReady,
                textStyle = style,
                cursorBrush = SolidColor(colors.primary),
            )
        }
    }
}

@Composable
private fun Options(model: SpeechModel) {
    val request = model.request
    Section {
        VoiceRow(model.voices, request.voice, model.isReady) { model.request = request.copy(voice = it) }
        RowDivider()
        OptionRow("Speed") {
            Slider(
                value = request.speed,
                onValueChange = { model.request = request.copy(speed = (it * 10).roundToInt() / 10f) },
                valueRange = 0.7f..2f,
                enabled = model.isReady,
                modifier = Modifier.weight(1f).padding(horizontal = 16.dp).semantics { contentDescription = "Speed" },
            )
            Text("%.1f×".format(request.speed), color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        RowDivider()
        OptionRow("Runs on") {
            SingleChoiceSegmentedButtonRow(Modifier.padding(start = 48.dp).weight(1f)) {
                Accelerator.entries.forEachIndexed { index, accelerator ->
                    SegmentedButton(
                        selected = model.accelerator == accelerator,
                        onClick = { model.choose(accelerator) },
                        shape = SegmentedButtonDefaults.itemShape(index, Accelerator.entries.size),
                        enabled = model.canChooseOptions,
                        icon = {},
                    ) { Text(accelerator.label) }
                }
            }
        }
        RowDivider()
        OptionRow("Fast mode", "Tiny differences in the sound") {
            Switch(
                checked = model.isFast,
                onCheckedChange = model::chooseFast,
                enabled = model.canChooseOptions,
                modifier = Modifier.semantics { contentDescription = "Fast mode" },
            )
        }
    }
}

/** Without a [caption], the [content] gets the width that the title leaves. */
@Composable
private fun OptionRow(
    title: String,
    caption: String? = null,
    modifier: Modifier = Modifier,
    content: @Composable RowScope.() -> Unit,
) {
    Row(
        modifier.fillMaxWidth().heightIn(min = 56.dp).padding(horizontal = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (caption == null) {
            Text(title)
        } else {
            Column(Modifier.weight(1f)) {
                Text(title)
                Caption(caption)
            }
        }
        content()
    }
}

@Composable
private fun VoiceRow(voices: List<String>, selected: String, isEnabled: Boolean, onSelect: (String) -> Unit) {
    var isOpen by remember { mutableStateOf(false) }
    // Kokoro's are codes, such as af_heart.
    fun title(voice: String) = if ('_' in voice) voice else voice.replaceFirstChar { it.uppercase() }
    OptionRow("Voice", modifier = Modifier.clickable(isEnabled) { isOpen = true }) {
        Box(Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) {
            Text("${title(selected)}  ▾", color = MaterialTheme.colorScheme.onSurfaceVariant)
            DropdownMenu(isOpen, onDismissRequest = { isOpen = false }) {
                for (voice in voices) {
                    DropdownMenuItem(text = { Text(title(voice)) }, onClick = {
                        onSelect(voice)
                        isOpen = false
                    })
                }
            }
        }
    }
}

/** Always in reach, below everything that scrolls. */
@Composable
private fun SpeakButtons(model: SpeechModel) {
    val keyboard = LocalSoftwareKeyboardController.current
    val button = Modifier.heightIn(min = 58.dp)
    val style = MaterialTheme.typography.titleMedium
    // Speak turns into Stop, and Pause grows beside it.
    val split by animateFloatAsState(if (model.isSpeaking) 1f else 0f, tween(300), label = "split")
    Row(Modifier.navigationBarsPadding().padding(horizontal = 16.dp, vertical = 12.dp)) {
        if (split > 0) {
            FilledTonalButton(
                onClick = { if (model.isPaused) model.resume() else model.pause() },
                modifier = button.weight(split).alpha(split),
                enabled = model.isSpeaking,
                colors = ButtonDefaults.filledTonalButtonColors().let {
                    it.copy(disabledContainerColor = it.containerColor, disabledContentColor = it.contentColor)
                },
                contentPadding = PaddingValues(0.dp),
            ) { Text(if (model.isPaused) "Resume" else "Pause", style = style, maxLines = 1, softWrap = false) }
            Spacer(Modifier.width(12.dp * split))
        }
        Button(
            onClick = {
                keyboard?.hide() // not by clearing the focus: Android 8 would give it back, and open the keyboard
                if (model.isSpeaking) model.stop() else model.speak()
            },
            enabled = model.isSpeaking || model.canSpeak,
            modifier = button.weight(1f),
            contentPadding = PaddingValues(16.dp),
        ) {
            AnimatedContent(
                if (model.isSpeaking) "Stop" else "Speak",
                transitionSpec = {
                    fadeIn(tween(300)) togetherWith fadeOut(tween(300)) using SizeTransform(clip = false)
                },
                contentAlignment = Alignment.Center,
                label = "speak or stop",
            ) { Text(it, style = style) }
        }
    }
}

/** Pushes what is below it down smoothly, and stays while it fades out. */
@Composable
private fun SlidingTimings(timings: Map<Accelerator, SpeechResult>) {
    var latest by remember { mutableStateOf(timings.toMap()) }
    if (timings.isNotEmpty()) latest = timings.toMap()
    AnimatedVisibility(
        timings.isNotEmpty(),
        enter = expandVertically(tween(400)) + fadeIn(tween(400, delayMillis = 100)),
        exit = shrinkVertically(tween(300)) + fadeOut(tween(200)),
    ) {
        Box(Modifier.padding(bottom = 18.dp)) { Timings(latest) }
    }
}

/** The accelerators side by side, for the same text and settings. */
@Composable
private fun Timings(timings: Map<Accelerator, SpeechResult>) {
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        for (accelerator in Accelerator.entries) {
            val result = timings[accelerator] ?: continue
            Box(Modifier.weight(1f)) {
                Section {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            "%.0f×".format(result.audio / result.computing),
                            color = MaterialTheme.colorScheme.primary,
                            style = MaterialTheme.typography.displaySmall,
                            fontWeight = FontWeight.Bold,
                        )
                        Caption("faster than real time on the ${accelerator.label}")
                        val speech = "%.1f s".format(result.audio.toDouble(DurationUnit.SECONDS))
                        Caption("$speech of speech in %,d ms".format(result.computing.inWholeMilliseconds))
                        Caption("First sound after %,d ms".format(result.firstAudio.inWholeMilliseconds))
                    }
                }
            }
        }
    }
}

@Composable
private fun Licences(onClose: () -> Unit) {
    val context = LocalContext.current
    // In parts, because the text is too long to lay out at once.
    val paragraphs = remember { BokbokTts.licences(context).split("\n\n") }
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
