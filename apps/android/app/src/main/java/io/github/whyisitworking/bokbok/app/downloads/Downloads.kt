package io.github.whyisitworking.bokbok.app.downloads

import io.github.whyisitworking.bokbok.app.voice.Model
import kotlin.math.roundToInt
import kotlinx.coroutines.flow.StateFlow

enum class Download(val title: String) {
    NANO("Kitten Nano"), MINI("Kitten Mini"), KOKORO("Kokoro"), CHATTERBOX("Chatterbox Nano"), TURBO("Chatterbox Turbo"),
    VOICE_MAKER("Voice maker")
}

/** Null for Pico, which is part of the app. */
val Model.download: Download? get() = when (this) {
    Model.PICO -> null
    Model.NANO -> Download.NANO
    Model.MINI -> Download.MINI
    Model.KOKORO -> Download.KOKORO
    Model.CHATTERBOX -> Download.CHATTERBOX
    Model.TURBO -> Download.TURBO
}

/** Sizes in bytes. */
sealed interface DownloadState {
    data object Absent : DownloadState
    data object WaitingForWifi : DownloadState
    /** Another download runs first. */
    data object Waiting : DownloadState
    data class Running(val received: Long, val total: Long) : DownloadState
    /** No connection. Goes on by itself when it is back, or with [Downloads.start]. */
    data class Stopped(val received: Long, val total: Long) : DownloadState
    data class NoSpace(val needed: Long, val free: Long) : DownloadState
    data object Ready : DownloadState
}

interface Downloads {
    val states: StateFlow<Map<Download, DownloadState>>
    fun size(download: Download): Long
    val picoSize: Long
    fun isOnWifi(): Boolean
    /** Only after the person has tapped a button with the size. [mobileToo] only after they agreed to that. */
    fun start(download: Download, mobileToo: Boolean)
    /** Keeps what is there for the next time. */
    fun cancel(download: Download)
    suspend fun delete(download: Download)
}

/** As the app shows sizes: 95 for 95.3 million bytes. */
fun megabytes(bytes: Long): Int = (bytes / 1_000_000.0).roundToInt()
