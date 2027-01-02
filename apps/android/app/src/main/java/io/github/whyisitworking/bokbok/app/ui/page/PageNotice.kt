package io.github.whyisitworking.bokbok.app.ui.page

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.megabytes
import io.github.whyisitworking.bokbok.app.page.Notice
import io.github.whyisitworking.bokbok.app.page.PageState
import io.github.whyisitworking.bokbok.app.ui.parts.IconAction
import io.github.whyisitworking.bokbok.app.ui.parts.LinkButton
import io.github.whyisitworking.bokbok.app.ui.parts.NoticeCard

/** The one notice between the text and the player. [download] is the state of the download that the notice is about. */
@Composable
internal fun PageNotice(page: PageState, download: DownloadState?, actions: PageActions, modifier: Modifier = Modifier) {
    when (val notice = page.notice) {
        Notice.LastTextInRecent -> NoticeCard(
            stringResource(R.string.last_text_in_recent),
            action = { LinkButton(stringResource(R.string.undo), actions.acceptNotice) },
            modifier = modifier,
        )
        Notice.GpuStopped -> NoticeCard(
            stringResource(R.string.gpu_stopped),
            action = { IconAction(R.drawable.ic_close, stringResource(R.string.close), actions.closeNotice, atEnd = true) },
            modifier = modifier,
        )
        is Notice.DownloadReady -> NoticeCard(
            stringResource(R.string.ready_notice, notice.voice.readyName),
            action = { LinkButton(stringResource(R.string.use_it), actions.acceptNotice) },
            modifier = modifier,
        )
        is Notice.Downloading -> {
            val title = notice.download.title
            val cancel: @Composable () -> Unit = {
                IconAction(R.drawable.ic_close, stringResource(R.string.cancel_download), actions.closeNotice, atEnd = true)
            }
            when (download) {
                is DownloadState.Running -> NoticeCard(
                    stringResource(R.string.download_progress, title, megabytes(download.received), megabytes(download.total)),
                    fraction = if (download.total > 0) download.received.toFloat() / download.total else 0f,
                    action = cancel,
                    modifier = modifier,
                )
                DownloadState.WaitingForWifi ->
                    NoticeCard(stringResource(R.string.starts_on_wifi, title), action = cancel, modifier = modifier)
                DownloadState.Waiting ->
                    NoticeCard(stringResource(R.string.download_waits, title), action = cancel, modifier = modifier)
                is DownloadState.Stopped -> NoticeCard(
                    stringResource(R.string.download_stopped, title, megabytes(download.received), megabytes(download.total)),
                    action = {
                        IconAction(R.drawable.ic_refresh, stringResource(R.string.try_again), actions.acceptNotice, atEnd = true)
                    },
                    modifier = modifier,
                )
                else -> NotEnglish(page, modifier)
            }
        }
        null -> NotEnglish(page, modifier)
    }
}

@Composable
private fun NotEnglish(page: PageState, modifier: Modifier) {
    if (!page.isEnglish) NoticeCard(stringResource(R.string.not_english), modifier = modifier)
}
