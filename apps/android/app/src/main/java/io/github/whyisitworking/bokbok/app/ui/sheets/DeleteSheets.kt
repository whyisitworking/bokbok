package io.github.whyisitworking.bokbok.app.ui.sheets

import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.megabytes
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.parts.BottomSheet
import io.github.whyisitworking.bokbok.app.ui.parts.MainButton
import io.github.whyisitworking.bokbok.app.ui.parts.SoftButton
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice

/** [ownVoice] is the label of the first own voice, or null if there is none. */
@Composable
fun DeleteDownloadSheet(download: Download, size: Long, ownVoice: String?, onDelete: () -> Unit, onKeep: () -> Unit) {
    val text = if (download == Download.CHATTERBOX && ownVoice != null) {
        stringResource(R.string.delete_chatterbox_text, ownVoice, megabytes(size))
    } else {
        stringResource(R.string.delete_engine_text, megabytes(size))
    }
    DeleteSheet(stringResource(R.string.delete_title, download.title), text, onDelete, onKeep)
}

/** For a mix too. */
@Composable
fun DeleteVoiceSheet(voice: Voice, onDelete: () -> Unit, onKeep: () -> Unit) {
    val title = stringResource(R.string.delete_voice_title, voice.label)
    DeleteSheet(title, stringResource(R.string.delete_voice_text), onDelete, onKeep)
}

@Composable
private fun DeleteSheet(title: String, text: String, onDelete: () -> Unit, onKeep: () -> Unit) {
    BottomSheet(title, onKeep) {
        Text(text, style = MaterialTheme.typography.bodyLarge)
        MainButton(stringResource(R.string.delete), onDelete, R.drawable.ic_delete, modifier = Modifier.fillMaxWidth())
        SoftButton(stringResource(R.string.keep), onKeep, modifier = Modifier.fillMaxWidth())
    }
}

@SheetPreviews
@Composable
private fun DeleteChatterboxPreview() = BokbokTheme {
    DeleteDownloadSheet(Download.CHATTERBOX, 494_000_000, "Me", {}, {})
}

@SheetPreviews
@Composable
private fun DeleteEnginePreview() = BokbokTheme {
    DeleteDownloadSheet(Download.KOKORO, 364_000_000, null, {}, {})
}

@SheetPreviews
@Composable
private fun DeleteVoicePreview() = BokbokTheme {
    DeleteVoiceSheet(Voice(Model.CHATTERBOX, "own-1", "Me", "own-1"), {}, {})
}
