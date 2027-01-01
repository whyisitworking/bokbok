package io.github.whyisitworking.bokbok.app.ui.parts

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Checkbox
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.style.TextAlign
import io.github.whyisitworking.bokbok.app.ui.Corner
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space
import kotlin.math.roundToInt

/** The chosen one: primaryContainer, onPrimaryContainer. The band: surfaceContainer, 40 high in 48. */
@Composable
fun <T> Tabs(all: List<T>, chosen: T, title: @Composable (T) -> String, onChoose: (T) -> Unit, modifier: Modifier = Modifier) {
    val band = MaterialTheme.colorScheme.surfaceContainer
    Row(
        modifier
            .fillMaxWidth()
            .selectableGroup()
            .drawBehind {
                val inset = Space.xs.toPx()
                val height = size.height - 2 * inset
                drawRoundRect(band, Offset(0f, inset), size.copy(height = height), CornerRadius(height / 2))
            },
    ) {
        all.forEach { tab ->
            val isChosen = tab == chosen
            Box(
                Modifier
                    .weight(1f)
                    .heightIn(min = Size.target)
                    .selectable(selected = isChosen, role = Role.Tab, onClick = { onChoose(tab) })
                    .padding(vertical = Space.xs),
                contentAlignment = Alignment.Center,
            ) {
                Box(
                    Modifier
                        .fillMaxWidth()
                        .heightIn(min = Size.smallButton)
                        .background(if (isChosen) MaterialTheme.colorScheme.primaryContainer else Color.Transparent, CircleShape),
                    contentAlignment = Alignment.Center,
                ) {
                    val style = MaterialTheme.typography.labelLarge
                    Text(
                        title(tab),
                        Modifier.padding(horizontal = Space.xs).shrunkToFit(),
                        style = style,
                        maxLines = 1,
                        softWrap = false,
                        color = if (isChosen) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurface,
                        textAlign = TextAlign.Center,
                    )
                }
            }
        }
    }
}

@Composable
fun NameField(label: String, value: String, onChange: (String) -> Unit, modifier: Modifier = Modifier) {
    OutlinedTextField(
        value = value,
        onValueChange = onChange,
        modifier = modifier.fillMaxWidth().heightIn(min = Size.button),
        label = { Text(label) },
        singleLine = true,
        shape = RoundedCornerShape(Corner.small),
    )
}

@Composable
fun TextArea(label: String, value: String, onChange: (String) -> Unit, modifier: Modifier = Modifier) {
    OutlinedTextField(
        value = value,
        onValueChange = onChange,
        modifier = modifier.fillMaxWidth().height(Size.textArea),
        label = { Text(label) },
        shape = RoundedCornerShape(Corner.small),
    )
}

@Composable
fun TickBox(text: String, isOn: Boolean, onChange: (Boolean) -> Unit, modifier: Modifier = Modifier) {
    Row(
        modifier
            .fillMaxWidth()
            .heightIn(min = Size.target)
            .toggleable(value = isOn, role = Role.Checkbox, onValueChange = onChange),
        horizontalArrangement = Arrangement.spacedBy(Space.m),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Checkbox(checked = isOn, onCheckedChange = null)
        Text(text, style = MaterialTheme.typography.bodyLarge)
    }
}

@Composable
fun ValueSlider(
    name: String,
    value: Float,
    range: ClosedFloatingPointRange<Float>,
    step: Float,
    spoken: String,
    onChange: (Float) -> Unit,
    modifier: Modifier = Modifier,
) {
    Slider(
        value = value,
        onValueChange = onChange,
        modifier = modifier.fillMaxWidth().semantics {
            contentDescription = name
            stateDescription = spoken
        },
        valueRange = range,
        // Material counts the stops between the two ends.
        steps = (((range.endInclusive - range.start) / step).roundToInt() - 1).coerceAtLeast(0),
        // A mix has 99 stops, which would show as a dotted line.
        colors = SliderDefaults.colors(activeTickColor = Color.Transparent, inactiveTickColor = Color.Transparent),
    )
}
