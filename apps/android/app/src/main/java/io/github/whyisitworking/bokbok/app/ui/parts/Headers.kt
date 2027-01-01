package io.github.whyisitworking.bokbok.app.ui.parts

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.page.TakesFirstFocus

@Composable
fun PageHeader(
    title: String,
    onBack: (() -> Unit)? = null,
    line: String? = null,
    actions: @Composable RowScope.() -> Unit = {},
    modifier: Modifier = Modifier,
) {
    Row(
        modifier.fillMaxWidth().heightIn(min = Size.topBar).padding(horizontal = Space.l),
        horizontalArrangement = Arrangement.spacedBy(Space.xs),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (onBack != null) IconAction(R.drawable.ic_arrow_back, stringResource(R.string.back), onBack, atStart = true)
        Column(Modifier.weight(1f)) {
            // With a second line the title is smaller, so that both fit the height.
            Text(
                title,
                Modifier.semantics { heading() },
                style = if (line == null) MaterialTheme.typography.titleLarge else MaterialTheme.typography.titleMedium,
                maxLines = if (line == null) 2 else 1,
                overflow = TextOverflow.Ellipsis,
            )
            if (line != null) {
                Text(line, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        actions()
    }
}

/** Header, then content at most 640 wide and centred, 16 at the edge, that scrolls if it has to. Handles the system bars and the keyboard. */
@Composable
fun Screen(
    title: String,
    onBack: () -> Unit,
    actions: @Composable RowScope.() -> Unit = {},
    bottom: (@Composable ColumnScope.() -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit,
    modifier: Modifier = Modifier,
) {
    Surface(
        modifier.fillMaxSize(),
        color = MaterialTheme.colorScheme.surface,
        contentColor = MaterialTheme.colorScheme.onSurface,
    ) {
        Column(Modifier.safeDrawingPadding(), horizontalAlignment = Alignment.CenterHorizontally) {
            Column(Modifier.widthIn(max = Size.content).fillMaxSize()) {
                // Over the header, so that it takes no room.
                Box {
                    TakesFirstFocus()
                    PageHeader(title, onBack, actions = actions)
                }
                Column(
                    Modifier
                        .weight(1f)
                        .fillMaxWidth()
                        .verticalScroll(rememberScrollState())
                        .padding(start = Space.l, top = Space.s, end = Space.l, bottom = Space.xl),
                    verticalArrangement = Arrangement.spacedBy(Space.l),
                    content = content,
                )
                if (bottom != null) {
                    Column(
                        Modifier.fillMaxWidth().padding(start = Space.l, end = Space.l, bottom = Space.xl),
                        verticalArrangement = Arrangement.spacedBy(Space.l),
                        content = bottom,
                    )
                }
            }
        }
    }
}
