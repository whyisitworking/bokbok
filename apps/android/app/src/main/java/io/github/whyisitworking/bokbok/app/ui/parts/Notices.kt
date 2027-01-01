package io.github.whyisitworking.bokbok.app.ui.parts

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import io.github.whyisitworking.bokbok.app.ui.Corner
import io.github.whyisitworking.bokbok.app.ui.Space

/** surfaceContainer, corner 12, 12 and 16 inside, bodyMedium. Announced once (LiveRegionMode.Polite). */
@Composable
fun NoticeCard(text: String, fraction: Float? = null, action: (@Composable () -> Unit)? = null, modifier: Modifier = Modifier) {
    Surface(
        modifier.fillMaxWidth(),
        shape = RoundedCornerShape(Corner.notice),
        color = MaterialTheme.colorScheme.surfaceContainer,
        contentColor = MaterialTheme.colorScheme.onSurface,
    ) {
        Row(
            Modifier.padding(horizontal = Space.l, vertical = Space.m),
            horizontalArrangement = Arrangement.spacedBy(Space.m),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(Space.s)) {
                // A notice with a bar counts up in its words: as a live region it would be read again at every step.
                Text(
                    text,
                    if (fraction == null) Modifier.semantics { liveRegion = LiveRegionMode.Polite } else Modifier,
                    style = MaterialTheme.typography.bodyMedium,
                )
                if (fraction != null) ProgressLine(fraction)
            }
            action?.invoke()
        }
    }
}
