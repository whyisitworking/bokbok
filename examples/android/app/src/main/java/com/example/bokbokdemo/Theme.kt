package com.example.bokbokdemo

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

/** Black and white, on neutral greys. */
private val dark = darkColorScheme(
    primary = Color(0xFFF5F5F5),
    onPrimary = Color(0xFF111111),
    secondaryContainer = Color(0xFF3A3A3C),
    onSecondaryContainer = Color.White,
    background = Color(0xFF0E0D0D),
    onBackground = Color(0xFFF3EFED),
    surface = Color(0xFF0E0D0D),
    onSurface = Color(0xFFF3EFED),
    onSurfaceVariant = Color(0xFFA39C98),
    surfaceContainer = Color(0xFF1D1B1A),
    surfaceContainerHighest = Color(0xFF383432),
    outline = Color(0xFF6B6461),
    outlineVariant = Color(0xFF302C2B),
)

private val light = lightColorScheme(
    primary = Color(0xFF1A1A1A),
    onPrimary = Color.White,
    secondaryContainer = Color(0xFFDEDCDB),
    onSecondaryContainer = Color(0xFF1A1A1A),
    background = Color(0xFFF5F2F0),
    onBackground = Color(0xFF1C1918),
    surface = Color(0xFFF5F2F0),
    onSurface = Color(0xFF1C1918),
    onSurfaceVariant = Color(0xFF6B6461),
    surfaceContainer = Color.White,
    surfaceContainerHighest = Color(0xFFE6E0DD),
    outline = Color(0xFF8A827E),
    outlineVariant = Color(0xFFECE7E4),
)

@Composable
fun BokbokTheme(content: @Composable () -> Unit) {
    MaterialTheme(if (isSystemInDarkTheme()) dark else light, content = content)
}

/** A group of rows on a card, under a small title. */
@Composable
fun Section(title: String? = null, content: @Composable ColumnScope.() -> Unit) {
    Column(Modifier.fillMaxWidth()) {
        if (title != null) {
            Text(
                title,
                Modifier.padding(start = 16.dp, bottom = 8.dp),
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                style = MaterialTheme.typography.labelLarge,
                fontWeight = FontWeight.Medium,
            )
        }
        Surface(shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.surfaceContainer) {
            Column(Modifier.fillMaxWidth(), content = content)
        }
    }
}

@Composable
fun RowDivider() {
    HorizontalDivider(Modifier.padding(start = 16.dp), color = MaterialTheme.colorScheme.outlineVariant)
}

@Composable
fun Caption(text: String, modifier: Modifier = Modifier) {
    Text(
        text,
        modifier,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
        style = MaterialTheme.typography.bodySmall,
    )
}

@Composable
fun ErrorText(message: String, modifier: Modifier = Modifier) {
    Text(message, modifier, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium)
}
