package io.github.whyisitworking.bokbok.app.ui.parts

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.ModalBottomSheetProperties
import androidx.compose.material3.SheetValue
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.ui.Corner
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space

/**
 * From the bottom: corners 28, surfaceContainerLowest, title in titleLarge, [beside] and a cross in one row of 48;
 * 16 between the parts. The parts below the title scroll, so [content] must not scroll on its own.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun BottomSheet(
    title: String,
    onClose: () -> Unit,
    canClose: Boolean = true,
    beside: (@Composable () -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    val closable by rememberUpdatedState(canClose)
    // The same function every time: a new one would make a new sheet state.
    val mayBecome = remember { { value: SheetValue -> value != SheetValue.Hidden || closable } }
    ModalBottomSheet(
        onDismissRequest = { if (closable) onClose() },
        sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true, confirmValueChange = mayBecome),
        sheetMaxWidth = Size.content,
        sheetGesturesEnabled = canClose,
        shape = RoundedCornerShape(topStart = Corner.sheet, topEnd = Corner.sheet),
        containerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
        contentColor = MaterialTheme.colorScheme.onSurface,
        dragHandle = null,
        properties = ModalBottomSheetProperties(shouldDismissOnBackPress = canClose, shouldDismissOnClickOutside = canClose),
    ) {
        Column(
            Modifier.fillMaxWidth().padding(start = Space.l, top = Space.s, end = Space.l, bottom = Space.xl),
            verticalArrangement = Arrangement.spacedBy(Space.l),
        ) {
            Row(
                Modifier.fillMaxWidth().heightIn(min = Size.target),
                horizontalArrangement = Arrangement.spacedBy(Space.m),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(title, Modifier.weight(1f).semantics { heading() }, style = MaterialTheme.typography.titleLarge)
                beside?.invoke()
                IconAction(R.drawable.ic_close, stringResource(R.string.close), onClose, enabled = canClose, atEnd = true)
            }
            Column(
                Modifier.weight(1f, fill = false).verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(Space.l),
                content = content,
            )
        }
    }
}
