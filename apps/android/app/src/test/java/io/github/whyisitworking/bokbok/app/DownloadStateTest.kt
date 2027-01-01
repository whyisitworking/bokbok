package io.github.whyisitworking.bokbok.app

import androidx.work.WorkInfo
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.downloadState
import org.junit.Assert.assertEquals
import org.junit.Test

class DownloadStateTest {
    private fun state(
        isThere: Boolean = false, work: WorkInfo.State? = null, needsWifi: Boolean = true, onWifi: Boolean = true,
        isConnected: Boolean = true, isFirst: Boolean = true, received: Long = 0, noSpace: DownloadState.NoSpace? = null,
    ) = downloadState(isThere, work, needsWifi, onWifi, isConnected, isFirst, received, 364, noSpace)

    @Test fun `tells what is going on`() {
        assertEquals(DownloadState.Ready, state(isThere = true))
        assertEquals(DownloadState.Absent, state())
        assertEquals(DownloadState.Absent, state(work = WorkInfo.State.CANCELLED, received = 142))
        assertEquals(DownloadState.Running(142, 364), state(work = WorkInfo.State.RUNNING, received = 142))
        assertEquals(DownloadState.Waiting, state(work = WorkInfo.State.RUNNING, isFirst = false))
        assertEquals(DownloadState.WaitingForWifi, state(work = WorkInfo.State.ENQUEUED, onWifi = false))
        assertEquals(DownloadState.WaitingForWifi, state(work = WorkInfo.State.ENQUEUED, onWifi = false, received = 142))
        assertEquals(DownloadState.Stopped(142, 364), state(work = WorkInfo.State.ENQUEUED, onWifi = false, isConnected = false, received = 142))
        assertEquals(DownloadState.Stopped(142, 364), state(work = WorkInfo.State.FAILED, received = 142))
        val full = DownloadState.NoSpace(364, 210)
        assertEquals(full, state(work = WorkInfo.State.FAILED, noSpace = full))
    }
}
