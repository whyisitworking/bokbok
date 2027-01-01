package io.github.whyisitworking.bokbok.app.ui.voice

import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.megabytes
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.parts.BottomSheet
import io.github.whyisitworking.bokbok.app.ui.parts.MainButton
import io.github.whyisitworking.bokbok.app.ui.parts.SoftButton
import io.github.whyisitworking.bokbok.app.voice.Model

@Composable
fun MobileDataSheet(
    downloads: List<Download>,
    size: (Download) -> Long,
    onWait: () -> Unit,
    onUseMobile: () -> Unit,
    onClose: () -> Unit,
) {
    BottomSheet(stringResource(R.string.mobile_title), onClose) {
        val total = megabytes(downloads.sumOf(size))
        Words(
            // Two at most: Chatterbox and its voice maker.
            if (downloads.size == 2) {
                stringResource(R.string.mobile_text_two, downloads[0].title, downloads[1].title, total)
            } else {
                stringResource(R.string.mobile_text, downloads.single().title, total)
            },
        )
        MainButton(stringResource(R.string.wait_for_wifi), onWait, R.drawable.ic_wifi, modifier = Modifier.fillMaxWidth())
        SoftButton(
            stringResource(R.string.use_mobile),
            onUseMobile,
            R.drawable.ic_signal_cellular_alt,
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

/** [smaller]: Kitten Nano, if it is not there and would fit. */
@Composable
fun NoSpaceSheet(
    download: Download,
    needed: Long,
    free: Long,
    smaller: Download?,
    size: (Download) -> Long,
    onFree: () -> Unit,
    onSmaller: () -> Unit,
    onClose: () -> Unit,
) {
    BottomSheet(stringResource(R.string.no_space_title), onClose) {
        Words(stringResource(R.string.no_space_text, download.title, megabytes(needed), megabytes(free)))
        MainButton(stringResource(R.string.free_up_space), onFree, modifier = Modifier.fillMaxWidth())
        if (smaller != null) {
            SoftButton(
                stringResource(R.string.get_size, smaller.title, megabytes(size(smaller))),
                onSmaller,
                R.drawable.ic_download,
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}

@Composable
fun DamagedSheet(
    model: Model,
    isMissing: Boolean,
    size: Long,
    onGet: () -> Unit,
    onUseKitten: () -> Unit,
    onClose: () -> Unit,
) {
    BottomSheet(stringResource(R.string.damaged_title, model.title), onClose) {
        Words(stringResource(if (isMissing) R.string.missing_text else R.string.damaged_text))
        MainButton(
            stringResource(R.string.get_again, model.title, megabytes(size)),
            onGet,
            R.drawable.ic_download,
            modifier = Modifier.fillMaxWidth(),
        )
        SoftButton(stringResource(R.string.use_kitten), onUseKitten, modifier = Modifier.fillMaxWidth())
    }
}

@Composable
private fun Words(text: String) = Text(text, style = MaterialTheme.typography.bodyLarge)

@LightAndDark
@Composable
private fun MobileDataPreview() = BokbokTheme {
    MobileDataSheet(listOf(Download.KOKORO), { 364_000_000L }, {}, {}, {})
}

@LightAndDark
@Composable
private fun NoSpacePreview() = BokbokTheme {
    NoSpaceSheet(Download.KOKORO, 364_000_000L, 210_000_000L, Download.NANO, { 95_000_000L }, {}, {}, {})
}

@LightAndDark
@Composable
private fun DamagedPreview() = BokbokTheme { DamagedSheet(Model.KOKORO, false, 364_000_000L, {}, {}, {}) }
