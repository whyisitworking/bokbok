package io.github.whyisitworking.bokbok.app.downloads

import android.content.Context
import androidx.work.CoroutineWorker
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import io.github.whyisitworking.bokbok.BokbokException
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.ChatterboxModel
import io.github.whyisitworking.bokbok.app.workNotification
import io.github.whyisitworking.bokbok.download.ChatterboxCloning
import io.github.whyisitworking.bokbok.download.download
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class DownloadWorker(context: Context, parameters: WorkerParameters) : CoroutineWorker(context, parameters) {
    override suspend fun doWork(): Result {
        val download = Download.valueOf(checkNotNull(inputData.getString(NAME)))
        val preferences = downloadPreferences(applicationContext)
        val received = MutableStateFlow(preferences.getLong(received(download), 0))
        setProgress(workDataOf(FIRST to !one.isLocked, RECEIVED to received.value))
        // Before the wait: a worker without it is stopped after ten minutes.
        show(download, received.value)
        return one.withLock {
            try {
                coroutineScope {
                    val report = launch {
                        received.collect {
                            preferences.edit().putLong(received(download), it).apply()
                            setProgress(workDataOf(FIRST to true, RECEIVED to it))
                            show(download, it)
                            delay(250)
                        }
                    }
                    fetch(download) { received.value = it }
                    report.cancel()
                }
                Result.success()
            } catch (e: BokbokException.Storage) {
                noSpace(spaceNeeded(applicationContext, download), spaceFree(applicationContext))
            } catch (e: BokbokException.Download) {
                // A phone that fills up in the middle is reported this way too, and trying again would not help.
                val needed = spaceNeeded(applicationContext, download)
                val free = spaceFree(applicationContext)
                if (free < needed) noSpace(needed, free) else Result.retry()
            } catch (e: BokbokException) {
                Result.failure()
            } finally {
                preferences.edit().putLong(received(download), received.value).apply()
            }
        }
    }

    private fun noSpace(needed: Long, free: Long) = Result.failure(workDataOf(NEEDED to needed, FREE to free))

    /** In the background Android may refuse it, and then the work goes on without. */
    private suspend fun show(download: Download, received: Long) {
        val fraction = received.toFloat() / downloadSize(download)
        runCatching { setForeground(workNotification(applicationContext, FIRST_ID + download.ordinal, download.title, fraction)) }
    }

    private suspend fun fetch(download: Download, received: (Long) -> Unit) {
        val context = applicationContext
        when (download) {
            Download.NANO -> BokbokModel.NANO.download(context) { received(it.received) }
            Download.MINI -> BokbokModel.MINI.download(context) { received(it.received) }
            Download.KOKORO -> BokbokModel.KOKORO.download(context) { received(it.received) }
            Download.CHATTERBOX -> ChatterboxModel.NANO.download(context) { received(it.received) }
            Download.TURBO -> ChatterboxModel.TURBO.download(context) { received(it.received) }
            Download.VOICE_MAKER -> ChatterboxCloning.download(context) { received(it.received) }
        }
    }

    companion object {
        const val NAME = "name"
        const val FIRST = "first"
        const val RECEIVED = "received"
        const val NEEDED = "needed"
        const val FREE = "free"
        private const val FIRST_ID = 100
        private val one = Mutex()
    }
}
