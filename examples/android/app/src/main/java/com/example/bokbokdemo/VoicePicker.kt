package com.example.bokbokdemo

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import io.github.whyisitworking.bokbok.BokbokVoice
import io.github.whyisitworking.bokbok.BokbokVoice.Accent
import io.github.whyisitworking.bokbok.BokbokVoice.Gender
import kotlinx.coroutines.launch

/** "Heart" for Kokoro's af_heart: the group says what the letters in front mean. */
fun voiceTitle(name: String): String = name.substringAfter('_').replaceFirstChar { it.uppercase() }

/**
 * All voices of a model at a glance. Choosing one closes the sheet.
 *
 * @param ownVoices Comes below them, and gets the function that chooses a voice.
 */
@OptIn(ExperimentalMaterial3Api::class) // the sheet
@Composable
fun VoicePicker(
    voices: List<BokbokVoice>, selected: String, onSelect: (String) -> Unit, onClose: () -> Unit,
    ownVoices: @Composable (choose: (String) -> Unit) -> Unit = {},
) {
    val sheet = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val scope = rememberCoroutineScope()
    fun choose(name: String) {
        onSelect(name)
        scope.launch { sheet.hide() }.invokeOnCompletion { onClose() }
    }
    ModalBottomSheet(onClose, sheetState = sheet, containerColor = MaterialTheme.colorScheme.background) {
        Column(
            Modifier.verticalScroll(rememberScrollState()).padding(start = 16.dp, end = 16.dp, bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(20.dp),
        ) {
            Text(
                "Voice",
                Modifier.padding(start = 16.dp).semantics { heading() },
                style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.Bold,
            )
            for ((title, group) in voices.groupBy(::groupTitle)) {
                Column(Modifier.selectableGroup(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Caption(title, Modifier.padding(start = 16.dp))
                    for (row in group.chunked(COLUMNS)) {
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            for (voice in row) {
                                VoicePill(voiceTitle(voice.name), voice.name == selected, Modifier.weight(1f)) {
                                    choose(voice.name)
                                }
                            }
                            repeat(COLUMNS - row.size) { Spacer(Modifier.weight(1f)) }
                        }
                    }
                }
            }
            ownVoices(::choose)
        }
    }
}

/** The voices that the user has made, each with a way to delete it, and the way to make another. */
@Composable
fun OwnVoices(
    names: List<String>, damaged: List<String>, selected: String, onSelect: (String) -> Unit, onDelete: (String) -> Unit,
    onClone: () -> Unit,
) {
    var deleted by remember { mutableStateOf<String?>(null) }
    Column(Modifier.selectableGroup(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Caption("Your voices", Modifier.padding(start = 16.dp))
        for (name in names + damaged) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (name in damaged) {
                    Text("$name (damaged)", Modifier.weight(1f).padding(horizontal = 16.dp))
                } else {
                    VoicePill(name, name == selected, Modifier.weight(1f)) { onSelect(name) }
                }
                TextButton(
                    { deleted = name }, Modifier.semantics { contentDescription = "Delete the voice $name" },
                ) { Text("Delete") }
            }
        }
        TextButton(onClone) { Text("Make a voice from a recording") }
    }
    deleted?.let { name ->
        AlertDialog(
            onDismissRequest = { deleted = null },
            title = { Text("Delete the voice $name?") },
            text = { Text("It cannot be brought back.") },
            confirmButton = {
                TextButton({
                    onDelete(name)
                    deleted = null
                }) { Text("Delete") }
            },
            dismissButton = { TextButton({ deleted = null }) { Text("Keep") } },
        )
    }
}

@Composable
private fun VoicePill(title: String, isSelected: Boolean, modifier: Modifier, onClick: () -> Unit) {
    val colors = MaterialTheme.colorScheme
    Surface(
        modifier.selectable(isSelected, role = Role.RadioButton, onClick = onClick),
        shape = CircleShape,
        color = if (isSelected) colors.primary else colors.surfaceContainer,
        contentColor = if (isSelected) colors.onPrimary else colors.onSurface,
    ) {
        Text(
            title,
            Modifier.fillMaxWidth().heightIn(min = 48.dp).padding(horizontal = 8.dp, vertical = 13.dp),
            fontWeight = if (isSelected) FontWeight.SemiBold else null,
            textAlign = TextAlign.Center,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            style = MaterialTheme.typography.bodyLarge,
        )
    }
}

/** Only what the authors of the model say: KittenML names no accents. */
private fun groupTitle(voice: BokbokVoice): String {
    val accent = when (voice.accent) {
        Accent.AMERICAN -> "American "
        Accent.BRITISH -> "British "
        null -> ""
    }
    val gender = when (voice.gender) {
        Gender.FEMALE -> "women"
        Gender.MALE -> "men"
        null -> "voices"
    }
    return (accent + gender).replaceFirstChar { it.uppercase() }
}

private const val COLUMNS = 3
