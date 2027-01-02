package io.github.whyisitworking.bokbok.app.downloads

import android.content.Context
import android.content.SharedPreferences
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.StatFs
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import androidx.work.await
import androidx.work.workDataOf
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.ChatterboxModel
import io.github.whyisitworking.bokbok.download.ChatterboxCloning
import io.github.whyisitworking.bokbok.download.deleteDownload
import io.github.whyisitworking.bokbok.download.downloadSize
import io.github.whyisitworking.bokbok.download.isDownloaded
import java.io.File
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update

class LibraryDownloads(context: Context, scope: CoroutineScope) : Downloads {
    private val context = context.applicationContext
    private val work = WorkManager.getInstance(this.context)
    private val connectivity = this.context.getSystemService(ConnectivityManager::class.java)
    private val preferences = downloadPreferences(this.context)
    private val noSpace = MutableStateFlow(emptyMap<Download, DownloadState.NoSpace>())
    /** Counts what [start], [cancel] and [delete] change outside of WorkManager. */
    private val changes = MutableStateFlow(0)

    override val states: StateFlow<Map<Download, DownloadState>> = combine(
        combine(Download.entries.map { work.getWorkInfosForUniqueWorkFlow(uniqueName(it)) }) { it.toList() },
        network(),
        noSpace,
        changes,
    ) { infos, network, full, _ ->
        Download.entries.associateWith { state(it, infos[it.ordinal].lastOrNull(), network, full[it]) }
    }.flowOn(Dispatchers.IO).stateIn(
        scope, SharingStarted.Eagerly,
        Download.entries.associateWith { if (isThere(it)) DownloadState.Ready else DownloadState.Absent },
    )

    override fun size(download: Download): Long = downloadSize(download)

    override val picoSize: Long get() = BokbokModel.PICO.downloadSize

    override fun isOnWifi(): Boolean = currentNetwork().onWifi

    override fun start(download: Download, mobileToo: Boolean) {
        val needed = spaceNeeded(context, download)
        val free = spaceFree(context)
        noSpace.update { if (free < needed) it + (download to DownloadState.NoSpace(needed, free)) else it - download }
        if (free < needed) return
        preferences.edit().putBoolean(asked(download), true).putBoolean(mobile(download), mobileToo).apply()
        val request = OneTimeWorkRequestBuilder<DownloadWorker>()
            .setInputData(workDataOf(DownloadWorker.NAME to download.name))
            .setConstraints(
                Constraints.Builder()
                    .setRequiredNetworkType(if (mobileToo) NetworkType.CONNECTED else NetworkType.UNMETERED)
                    .build(),
            )
            .setBackoffCriteria(BackoffPolicy.LINEAR, 30, TimeUnit.SECONDS)
            .build()
        work.enqueueUniqueWork(uniqueName(download), ExistingWorkPolicy.REPLACE, request)
        changes.update { it + 1 }
    }

    // A failed work stays in WorkManager, so "asked" is what makes it go from the page.
    override fun cancel(download: Download) {
        preferences.edit().putBoolean(asked(download), false).apply()
        work.cancelUniqueWork(uniqueName(download))
        noSpace.update { it - download }
        changes.update { it + 1 }
    }

    override suspend fun delete(download: Download) {
        cancel(download)
        work.cancelUniqueWork(uniqueName(download)).await()
        preferences.edit().remove(received(download)).apply()
        try {
            when (download) {
                Download.NANO -> BokbokModel.NANO.deleteDownload(context)
                Download.MINI -> BokbokModel.MINI.deleteDownload(context)
                Download.KOKORO -> BokbokModel.KOKORO.deleteDownload(context)
                Download.CHATTERBOX -> ChatterboxModel.NANO.deleteDownload(context)
                Download.TURBO -> ChatterboxModel.TURBO.deleteDownload(context)
                Download.VOICE_MAKER -> ChatterboxCloning.deleteDownload(context)
            }
        } finally {
            changes.update { it + 1 }
        }
    }

    private fun isThere(download: Download) = when (download) {
        Download.NANO -> BokbokModel.NANO.isDownloaded(context)
        Download.MINI -> BokbokModel.MINI.isDownloaded(context)
        Download.KOKORO -> BokbokModel.KOKORO.isDownloaded(context)
        Download.CHATTERBOX -> ChatterboxModel.NANO.isDownloaded(context)
        Download.TURBO -> ChatterboxModel.TURBO.isDownloaded(context)
        Download.VOICE_MAKER -> ChatterboxCloning.isDownloaded(context)
    }

    private fun state(download: Download, info: WorkInfo?, network: Connection, full: DownloadState.NoSpace?): DownloadState {
        val asked = info?.takeIf { preferences.getBoolean(asked(download), false) }
        val failedFull = asked?.takeIf { it.state == WorkInfo.State.FAILED }?.outputData
            ?.let { data ->
                val needed = data.getLong(DownloadWorker.NEEDED, 0)
                if (needed > 0) DownloadState.NoSpace(needed, data.getLong(DownloadWorker.FREE, 0)) else null
            }
        return downloadState(
            isThere(download), asked?.state, !preferences.getBoolean(mobile(download), false), network.onWifi,
            network.isConnected, asked?.progress?.getBoolean(DownloadWorker.FIRST, true) ?: true,
            preferences.getLong(received(download), 0), size(download), full ?: failedFull,
        )
    }

    private fun network(): Flow<Connection> = callbackFlow {
        val callback = object : ConnectivityManager.NetworkCallback() {
            override fun onCapabilitiesChanged(network: Network, capabilities: NetworkCapabilities) {
                trySend(connection(capabilities))
            }

            override fun onLost(network: Network) {
                trySend(connection(null))
            }
        }
        trySend(currentNetwork())
        connectivity.registerDefaultNetworkCallback(callback)
        awaitClose { connectivity.unregisterNetworkCallback(callback) }
    }.distinctUntilChanged()

    private fun currentNetwork() = connection(connectivity.getNetworkCapabilities(connectivity.activeNetwork))

    private fun connection(capabilities: NetworkCapabilities?) = Connection(
        isConnected = capabilities != null,
        onWifi = capabilities?.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) == true,
    )

    private data class Connection(val isConnected: Boolean, val onWifi: Boolean)
}

/** What the page shows for a download. Pure, for the test. */
fun downloadState(
    isThere: Boolean, work: WorkInfo.State?, needsWifi: Boolean, onWifi: Boolean, isConnected: Boolean,
    isFirst: Boolean, received: Long, total: Long, noSpace: DownloadState.NoSpace?,
): DownloadState = when {
    isThere -> DownloadState.Ready
    noSpace != null -> noSpace
    work == WorkInfo.State.FAILED -> DownloadState.Stopped(received, total)
    work == WorkInfo.State.RUNNING -> if (isFirst) DownloadState.Running(received, total) else DownloadState.Waiting
    work == WorkInfo.State.ENQUEUED || work == WorkInfo.State.BLOCKED -> when {
        !isConnected -> DownloadState.Stopped(received, total)
        needsWifi && !onWifi -> DownloadState.WaitingForWifi
        // About to start, or about to try again.
        else -> DownloadState.Running(received, total)
    }
    else -> DownloadState.Absent
}

internal fun downloadSize(download: Download): Long = when (download) {
    Download.NANO -> BokbokModel.NANO.downloadSize
    Download.MINI -> BokbokModel.MINI.downloadSize
    Download.KOKORO -> BokbokModel.KOKORO.downloadSize
    Download.CHATTERBOX -> ChatterboxModel.NANO.downloadSize
    Download.TURBO -> ChatterboxModel.TURBO.downloadSize
    Download.VOICE_MAKER -> ChatterboxCloning.downloadSize
}

/** What is still to be fetched and 50 MB to spare. */
internal fun spaceNeeded(context: Context, download: Download): Long =
    (downloadSize(download) - onDisk(context, download)).coerceAtLeast(0) + 50_000_000

// Measured, since the number in the preferences stays high when the library throws away a damaged partial file.
private fun onDisk(context: Context, download: Download): Long {
    // Where the library keeps its files: <folder>/<revision>/<name>, with ".part" while incomplete.
    val (folder, names) = when (download) {
        Download.NANO -> "bokbok" to listOf("nano", "en_frontend")
        Download.MINI -> "bokbok" to listOf("mini", "en_frontend")
        Download.KOKORO -> "bokbok" to listOf("kokoro", "en_frontend")
        Download.CHATTERBOX -> "bokbok-chatterbox" to listOf("chatterbox_nano")
        Download.TURBO -> "bokbok-chatterbox-turbo" to listOf("chatterbox_turbo")
        Download.VOICE_MAKER -> "bokbok-chatterbox-cloning" to listOf("chatterbox_nano_clone")
    }
    return File(context.noBackupFilesDir, folder).walk()
        // The copies of the app's own voice are no part of a download.
        .onEnter { !it.name.startsWith("assets-") }
        .filter { file -> file.isFile && names.any { file.name.startsWith(it) } }
        .sumOf { it.length() }
}

internal fun spaceFree(context: Context): Long = StatFs(context.noBackupFilesDir.path).availableBytes

internal fun downloadPreferences(context: Context): SharedPreferences =
    context.getSharedPreferences("downloads", Context.MODE_PRIVATE)

internal fun received(download: Download) = "received-${download.name}"
private fun asked(download: Download) = "asked-${download.name}"
private fun mobile(download: Download) = "mobile-${download.name}"
private fun uniqueName(download: Download) = "download-${download.name}"
