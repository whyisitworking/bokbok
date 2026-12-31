package com.example.bokbokdemo

import android.Manifest
import androidx.activity.compose.BackHandler
import androidx.activity.compose.LocalActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect

/** About 15 seconds, with many of the sounds of English. */
private const val TEXT_TO_READ =
    "Last summer we rented a small house by the lake. Every morning, a grey heron stood on the old wooden pier and " +
        "watched the water. Could it see us through the window? We never knew, but on the last day it left a feather."

/** From a recording to a voice of the user's own. */
@Composable
fun CloneScreen(clone: CloneModel, speech: SpeechModel) {
    BackHandler { clone.close() }
    val activity = LocalActivity.current
    LifecycleEventEffect(Lifecycle.Event.ON_STOP) {
        // Not if the phone is only turned.
        if (activity?.isChangingConfigurations != true) clone.stopRecording()
    }
    Scaffold(Modifier.imePadding(), bottomBar = { MakeButton(clone, speech) }) { padding ->
        Column(
            Modifier.padding(padding).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(18.dp),
        ) {
            Row(Modifier.padding(start = 16.dp, top = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "Your voice",
                    Modifier.weight(1f),
                    style = MaterialTheme.typography.headlineLarge,
                    fontWeight = FontWeight.Bold,
                )
                TextButton(clone::close, enabled = !clone.isMaking) { Text("Cancel") }
            }
            Text("Only record your own voice, or one you may use.", Modifier.padding(horizontal = 16.dp))
            if (!clone.isDownloaded) CloningFile(clone)
            Section("Read this aloud, in a quiet room") {
                Text(TEXT_TO_READ, Modifier.padding(16.dp), style = MaterialTheme.typography.titleLarge.copy(
                    fontWeight = FontWeight.Normal,
                ))
                RowDivider()
                Recording(clone)
            }
            clone.error?.let { ErrorText(it, Modifier.padding(horizontal = 16.dp)) }
            Section("Name") { NameField(clone) }
            Caption(
                "The voice stays on this phone, in this app. The recording is deleted when the voice is made.",
                Modifier.padding(start = 16.dp, end = 16.dp, bottom = 16.dp),
            )
        }
    }
}

/** Nothing else needs it, so it is not a part of the model. */
@Composable
private fun CloningFile(clone: CloneModel) {
    val size = megabytes(clone.downloadSize)
    Section {
        Column(Modifier.padding(horizontal = 16.dp, vertical = 9.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Download for making voices")
                    Caption(
                        if (clone.isDownloading) "${megabytes(clone.progress?.received ?: 0)} of $size"
                        else "$size, once, from Hugging Face"
                    )
                }
                if (clone.isDownloading) {
                    TextButton(clone::cancelDownload) { Text("Cancel") }
                } else {
                    TextButton(clone::download) { Text("Download") }
                }
            }
            if (clone.isDownloading) Progress { clone.progress?.fraction ?: 0f }
        }
    }
}

@Composable
private fun Recording(clone: CloneModel) {
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
        if (isGranted) clone.record() else clone.microphoneRefused()
    }
    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        if (clone.isRecording) {
            Caption("%.0f of %d seconds".format(clone.seconds, VoiceRecorder.MAX_SECONDS))
            Progress(Modifier.clearAndSetSemantics {}) { clone.level }
        } else if (clone.hasRecording) {
            Caption("Recorded %.0f seconds".format(clone.seconds))
        }
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            val button = Modifier.weight(1f).heightIn(min = 48.dp)
            if (clone.isRecording) {
                Button(clone::stopRecording, button) { Text("Stop") }
            } else {
                if (clone.hasRecording) {
                    FilledTonalButton(
                        if (clone.isPlaying) clone::stopListening else clone::listen, button, enabled = !clone.isMaking,
                    ) { Text(if (clone.isPlaying) "Stop" else "Listen") }
                }
                // Returns at once if the user has allowed it before.
                FilledTonalButton(
                    { permission.launch(Manifest.permission.RECORD_AUDIO) }, button, enabled = !clone.isMaking,
                    contentPadding = PaddingValues(horizontal = 8.dp),
                ) { Text(if (clone.hasRecording) "Record again" else "Record", maxLines = 1) }
            }
        }
    }
}

@Composable
private fun NameField(clone: CloneModel) {
    val colors = MaterialTheme.colorScheme
    BasicTextField(
        value = clone.name,
        onValueChange = { clone.name = it },
        modifier = Modifier.fillMaxWidth().padding(16.dp).semantics { contentDescription = "Name of the voice" },
        enabled = !clone.isMaking,
        singleLine = true,
        textStyle = MaterialTheme.typography.bodyLarge.copy(color = colors.onSurface),
        cursorBrush = SolidColor(colors.primary),
        decorationBox = { field ->
            if (clone.name.isEmpty()) Text("For example, Me", color = colors.outline)
            field()
        },
    )
}

@Composable
private fun MakeButton(clone: CloneModel, speech: SpeechModel) {
    Button(
        onClick = { clone.makeVoice(speech) },
        modifier = Modifier.navigationBarsPadding().padding(horizontal = 16.dp, vertical = 12.dp).fillMaxWidth()
            .heightIn(min = 58.dp),
        enabled = clone.canMakeVoice(speech),
    ) {
        if (clone.isMaking) {
            CircularProgressIndicator(Modifier.padding(end = 12.dp).size(20.dp), strokeWidth = 2.dp)
        }
        Text(if (clone.isMaking) "Making the voice" else "Make voice", style = MaterialTheme.typography.titleMedium)
    }
}

@Composable
private fun Progress(modifier: Modifier = Modifier, fraction: () -> Float) {
    LinearProgressIndicator(
        progress = fraction,
        modifier = modifier.fillMaxWidth().padding(vertical = 3.dp),
        trackColor = MaterialTheme.colorScheme.surfaceContainerHighest,
        gapSize = 0.dp,
        drawStopIndicator = {},
    )
}
