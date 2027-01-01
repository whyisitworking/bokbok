package io.github.whyisitworking.bokbok.app.ui.parts

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.toggleable
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import io.github.whyisitworking.bokbok.app.ui.DIMMED
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space

/**
 * [end]: at the end of the row, on one edge in all rows. The whole row is one button if [onClick] is given.
 * [lead] 0 keeps the place of an icon empty, so that the words line up with the rows that have one.
 */
@Composable
fun ListRow(
    title: String,
    line: String? = null,
    lead: Int? = null,
    onClick: (() -> Unit)? = null,
    end: (@Composable () -> Unit)? = null,
    modifier: Modifier = Modifier,
) {
    val rule = MaterialTheme.colorScheme.outlineVariant
    Row(
        modifier
            .fillMaxWidth()
            .heightIn(min = if (line == null) Size.row else Size.tallRow)
            .drawBehind {
                val width = Size.line.toPx()
                drawLine(rule, Offset(0f, width / 2), Offset(size.width, width / 2), width)
            }
            .then(if (onClick == null) Modifier else Modifier.clickable(role = Role.Button, onClick = onClick))
            .padding(vertical = if (line == null) Space.xs else Space.s),
        horizontalArrangement = Arrangement.spacedBy(Space.m),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (lead != null) {
            if (lead == 0) Spacer(Modifier.size(Size.icon))
            else Icon(painterResource(lead), null, Modifier.size(Size.icon))
        }
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            if (line != null) {
                Text(line, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        end?.invoke()
    }
}

@Composable
fun SwitchRow(
    title: String,
    line: String?,
    isOn: Boolean,
    onChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
) {
    ListRow(
        title = title,
        line = line,
        modifier = modifier
            .alpha(if (enabled) 1f else DIMMED)
            .toggleable(value = isOn, enabled = enabled, role = Role.Switch, onValueChange = onChange),
        end = {
            Switch(
                checked = isOn,
                onCheckedChange = null,
                colors = SwitchDefaults.colors(
                    uncheckedTrackColor = MaterialTheme.colorScheme.outline,
                    uncheckedBorderColor = MaterialTheme.colorScheme.outline,
                    uncheckedThumbColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                ),
            )
        },
    )
}
