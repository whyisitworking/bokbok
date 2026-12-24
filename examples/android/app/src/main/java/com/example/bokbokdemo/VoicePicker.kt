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
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import io.github.whyisitworking.bokbok.BokbokVoice
import io.github.whyisitworking.bokbok.BokbokVoice.Accent
import io.github.whyisitworking.bokbok.BokbokVoice.Gender
import kotlinx.coroutines.launch

/** "Heart" for Kokoro's af_heart: the group says what the letters in front mean. */
fun voiceTitle(name: String): String = name.substringAfter('_').replaceFirstChar { it.uppercase() }

/** All voices of a model at a glance. Choosing one closes the sheet. */
@OptIn(ExperimentalMaterial3Api::class) // the sheet
@Composable
fun VoicePicker(voices: List<BokbokVoice>, selected: String, onSelect: (String) -> Unit, onClose: () -> Unit) {
    val sheet = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val scope = rememberCoroutineScope()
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
                                    onSelect(voice.name)
                                    scope.launch { sheet.hide() }.invokeOnCompletion { onClose() }
                                }
                            }
                            repeat(COLUMNS - row.size) { Spacer(Modifier.weight(1f)) }
                        }
                    }
                }
            }
        }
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
