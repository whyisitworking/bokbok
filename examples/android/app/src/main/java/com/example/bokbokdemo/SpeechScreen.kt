package com.example.bokbokdemo

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.SizeTransform
import androidx.compose.animation.core.VisibilityThreshold
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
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
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import io.github.whyisitworking.bokbok.Accelerator
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.ChatterboxMethod
import io.github.whyisitworking.bokbok.SpeechResult
import kotlin.math.roundToInt
import kotlin.time.DurationUnit

private val Accelerator.label get() = if (this == Accelerator.CPU) "CPU" else "GPU"

private val ChatterboxMethod.label get() = when (this) {
    ChatterboxMethod.FAST -> "Fast"
    ChatterboxMethod.BALANCED -> "Balanced"
    ChatterboxMethod.ORIGINAL -> "Original"
}

@Composable
fun SpeechScreen(model: SpeechModel, onClone: () -> Unit) {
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
                Options(model, onClone)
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
private fun Options(model: SpeechModel, onClone: () -> Unit) {
    Section {
        VoiceRow(model, onClone)
        val isChatterbox = model.model?.isChatterbox == true
        if (!isChatterbox) {
            RowDivider()
            SpeedRow(model)
        }
        RowDivider()
        OptionRow("Runs on") {
            Choice(Accelerator.entries, model.options.accelerator, { it.label }, model.canChooseOptions, model::choose)
        }
        RowDivider()
        if (isChatterbox) {
            OptionRow("Method") {
                Choice(ChatterboxMethod.entries, model.method, { it.label }, model.canChooseOptions, model::choose)
            }
        } else {
            OptionRow("Fast mode", "Tiny differences in the sound") {
                Switch(
                    checked = model.options.isFast,
                    onCheckedChange = model::chooseFast,
                    enabled = model.canChooseOptions,
                    modifier = Modifier.semantics { contentDescription = "Fast mode" },
                )
            }
        }
    }
}

@Composable
private fun SpeedRow(model: SpeechModel) {
    val request = model.request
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
}

/** One of a few, side by side. */
@Composable
private fun <T> RowScope.Choice(
    all: List<T>, selected: T, label: (T) -> String, isEnabled: Boolean, onSelect: (T) -> Unit,
) {
    SingleChoiceSegmentedButtonRow(Modifier.padding(start = if (all.size > 2) 16.dp else 48.dp).weight(1f)) {
        all.forEachIndexed { index, one ->
            SegmentedButton(
                selected = one == selected,
                onClick = { onSelect(one) },
                shape = SegmentedButtonDefaults.itemShape(index, all.size),
                enabled = isEnabled,
                icon = {},
            ) { Text(label(one), maxLines = 1) }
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
private fun VoiceRow(model: SpeechModel, onClone: () -> Unit) {
    var isOpen by remember { mutableStateOf(false) }
    val selected = model.request.voice
    OptionRow("Voice", modifier = Modifier.clickable(model.isReady) { isOpen = true }) {
        Spacer(Modifier.weight(1f))
        val title = if (selected in model.ownVoices) selected else voiceTitle(selected)
        Text("$title  ▾", color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
    val voices = model.model?.voices
    if (isOpen && voices != null) {
        fun choose(voice: String) { model.request = model.request.copy(voice = voice) }
        VoicePicker(voices, selected, ::choose, onClose = { isOpen = false }) { onSelect ->
            if (model.model?.isChatterbox == true) {
                OwnVoices(model.ownVoices, model.damagedVoices, selected, onSelect, model::deleteVoice) {
                    model.stop() // otherwise the microphone would hear it
                    onClone()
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
    val split by animateFloatAsState(if (model.isSpeaking) 1f else 0f, lively(), label = "split")
    Row(Modifier.navigationBarsPadding().padding(horizontal = 16.dp, vertical = 12.dp)) {
        if (split > 0) {
            FilledTonalButton(
                onClick = { if (model.isPaused) model.resume() else model.pause() },
                modifier = button.weight(split).alpha(split.coerceAtMost(1f)),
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
                    fadeIn(tween(220)) togetherWith fadeOut(tween(160)) using SizeTransform(clip = false)
                },
                contentAlignment = Alignment.Center,
                label = "speak or stop",
            ) { Text(it, style = style) }
        }
    }
}

/** Starts fast, and goes a little too far before it settles. */
private fun <T> lively(threshold: T? = null) = spring(dampingRatio = 0.72f, stiffness = 195f, threshold)

/** Pushes what is below it down smoothly, and stays while it fades out. */
@Composable
private fun SlidingTimings(timings: Map<Accelerator, SpeechResult>) {
    var latest by remember { mutableStateOf(timings.toMap()) }
    if (timings.isNotEmpty()) latest = timings.toMap()
    AnimatedVisibility(
        timings.isNotEmpty(),
        enter = expandVertically(lively(IntSize.VisibilityThreshold)) + fadeIn(tween(250, delayMillis = 80)),
        exit = shrinkVertically(lively(IntSize.VisibilityThreshold)) + fadeOut(tween(160)),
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
            val speedup = result.audio / result.computing
            Box(Modifier.weight(1f)) {
                Section {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            (if (speedup < 10) "%.1f×" else "%.0f×").format(speedup),
                            color = MaterialTheme.colorScheme.primary,
                            style = MaterialTheme.typography.displaySmall,
                            fontWeight = FontWeight.Bold,
                        )
                        Caption("${if (speedup < 1) "" else "faster than "}real time on the ${accelerator.label}")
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
