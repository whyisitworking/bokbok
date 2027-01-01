package io.github.whyisitworking.bokbok.app.ui.sheets

import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.page.Sheet
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.parts.BottomSheet
import io.github.whyisitworking.bokbok.app.ui.parts.MainButton

@Composable
fun OnlyLinkSheet(onClose: () -> Unit) {
    BottomSheet(stringResource(R.string.link_title), onClose) {
        Text(stringResource(R.string.link_text), style = MaterialTheme.typography.bodyLarge)
    }
}

/** For [Sheet.NoText], [Sheet.LockedBook] and [Sheet.Unreadable]. */
@Composable
fun FileProblemSheet(sheet: Sheet, onOpenAnother: () -> Unit, onClose: () -> Unit) {
    val title: Int
    val text: String
    when (sheet) {
        is Sheet.NoText -> {
            title = R.string.no_text_title
            text = stringResource(R.string.no_text_text, sheet.file)
        }
        Sheet.LockedBook -> {
            title = R.string.locked_title
            text = stringResource(R.string.locked_text)
        }
        is Sheet.Unreadable -> {
            title = R.string.unreadable_title
            text = stringResource(R.string.unreadable_text, sheet.file)
        }
        else -> error("Not a problem with a file: $sheet")
    }
    BottomSheet(stringResource(title), onClose) {
        Text(text, style = MaterialTheme.typography.bodyLarge)
        MainButton(
            stringResource(R.string.open_another),
            onOpenAnother,
            R.drawable.ic_folder_open,
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

@SheetPreviews
@Composable
private fun OnlyLinkPreview() = BokbokTheme { OnlyLinkSheet {} }

@SheetPreviews
@Composable
private fun NoTextPreview() = BokbokTheme { FileProblemSheet(Sheet.NoText("Scan 12.pdf"), {}, {}) }

@SheetPreviews
@Composable
private fun LockedBookPreview() = BokbokTheme { FileProblemSheet(Sheet.LockedBook, {}, {}) }

@SheetPreviews
@Composable
private fun UnreadablePreview() = BokbokTheme { FileProblemSheet(Sheet.Unreadable("Notes.docx"), {}, {}) }
