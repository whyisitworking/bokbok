package io.github.whyisitworking.bokbok.app.ui.parts

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonColors
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import io.github.whyisitworking.bokbok.app.ui.DIMMED
import io.github.whyisitworking.bokbok.app.ui.LARGE_LETTERS
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.iconInset

@Composable
fun MainButton(text: String, onClick: () -> Unit, icon: Int? = null, enabled: Boolean = true, modifier: Modifier = Modifier) {
    BigButton(text, onClick, icon, enabled, ButtonDefaults.buttonColors(), modifier)
}

@Composable
fun SoftButton(text: String, onClick: () -> Unit, icon: Int? = null, enabled: Boolean = true, modifier: Modifier = Modifier) {
    BigButton(text, onClick, icon, enabled, softColors(), modifier)
}

@Composable
private fun softColors() = ButtonDefaults.buttonColors(
    containerColor = MaterialTheme.colorScheme.surfaceContainer,
    contentColor = MaterialTheme.colorScheme.onSurface,
)

@Composable
private fun BigButton(text: String, onClick: () -> Unit, icon: Int?, enabled: Boolean, colors: ButtonColors, modifier: Modifier) {
    // With large letters two buttons side by side would cut their words.
    val side = if (LocalDensity.current.fontScale > LARGE_LETTERS) Space.s else Space.xl
    Button(
        onClick = onClick,
        modifier = modifier.heightIn(min = Size.button),
        enabled = enabled,
        shape = CircleShape,
        colors = colors,
        contentPadding = PaddingValues(horizontal = side, vertical = Space.s),
    ) {
        if (icon != null) {
            Icon(painterResource(icon), null, Modifier.size(Size.icon))
            Spacer(Modifier.width(Space.s))
        }
        Text(text, style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
    }
}

@Composable
fun SmallButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier) {
    Button(
        onClick = onClick,
        modifier = modifier.heightIn(min = Size.smallButton),
        shape = CircleShape,
        colors = softColors(),
        contentPadding = PaddingValues(horizontal = Space.l, vertical = Space.s),
    ) {
        Text(text, style = MaterialTheme.typography.labelLarge)
    }
}

/** Not Material's TextButton: its smallest width would leave space at the sides of a short word. */
@Composable
fun LinkButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier) {
    Box(
        modifier.heightIn(min = Size.target).clickable(role = Role.Button, onClick = onClick),
        contentAlignment = Alignment.CenterStart,
    ) {
        Text(text, style = MaterialTheme.typography.labelLarge, textDecoration = TextDecoration.Underline)
    }
}

/** 24 in 48. [atEnd], [atStart]: pulled out by iconInset, so that the icon stands on the edge. */
@Composable
fun IconAction(
    icon: Int,
    name: String,
    onClick: () -> Unit,
    enabled: Boolean = true,
    atStart: Boolean = false,
    atEnd: Boolean = false,
    modifier: Modifier = Modifier,
) {
    IconButton(
        onClick = onClick,
        modifier = modifier.pulledOut(atStart, atEnd),
        enabled = enabled,
        colors = IconButtonDefaults.iconButtonColors(disabledContentColor = LocalContentColor.current.copy(alpha = DIMMED)),
    ) {
        Icon(painterResource(icon), name, Modifier.size(Size.icon))
    }
}

/** Takes less room than it draws, so that it reaches into the padding around it. */
private fun Modifier.pulledOut(atStart: Boolean, atEnd: Boolean): Modifier = layout { measurable, constraints ->
    val placeable = measurable.measure(constraints)
    val start = if (atStart) iconInset.roundToPx() else 0
    val end = if (atEnd) iconInset.roundToPx() else 0
    // A very narrow window leaves the button less than what is taken off.
    layout((placeable.width - start - end).coerceAtLeast(0), placeable.height) { placeable.placeRelative(-start, 0) }
}

/** 72 x 56, primary, or outlineVariant with onSurfaceVariant if not enabled. */
@Composable
fun RoundAction(icon: Int, name: String, onClick: () -> Unit, enabled: Boolean = true, modifier: Modifier = Modifier) {
    FilledIconButton(
        onClick = onClick,
        modifier = modifier.size(Size.playWidth, Size.playHeight),
        enabled = enabled,
        shape = CircleShape,
        colors = IconButtonDefaults.filledIconButtonColors(
            containerColor = MaterialTheme.colorScheme.primary,
            contentColor = MaterialTheme.colorScheme.onPrimary,
            disabledContainerColor = MaterialTheme.colorScheme.outlineVariant,
            disabledContentColor = MaterialTheme.colorScheme.onSurfaceVariant,
        ),
    ) {
        Icon(painterResource(icon), name, Modifier.size(Size.icon))
    }
}
