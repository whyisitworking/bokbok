package io.github.whyisitworking.bokbok.app.voice

import android.content.Context
import io.github.whyisitworking.bokbok.app.data.VoiceShelf
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.Downloads
import io.github.whyisitworking.bokbok.app.downloads.download
import io.github.whyisitworking.bokbok.download.ChatterboxCloning
import io.github.whyisitworking.bokbok.makeVoice
import java.io.File
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private const val MIN_RECORDING_SECONDS = 8

sealed interface OwnStep {
    data object Start : OwnStep
    /** [problem]: too short (its seconds), no sound, or no voice could be made. */
    data class Read(val problem: Problem? = null) : OwnStep
    data class Recording(val seconds: Float) : OwnStep
    data class Listen(val seconds: Float) : OwnStep
    /** [held] is the download that keeps it from going on, and its state. Null while one is running. */
    data class Downloading(val received: Long, val total: Long, val held: Pair<Download, DownloadState>? = null) : OwnStep
    data class Making(val name: String) : OwnStep
    data class Ready(val voice: Voice) : OwnStep
    sealed interface Problem {
        data class TooShort(val seconds: Int) : Problem
        data object NoSound : Problem
        data object NoVoice : Problem
    }
}

/** From the recording to the voice. The recording is in memory only, and only until there is a voice. */
class OwnVoiceMaker(
    private val scope: CoroutineScope,
    private val microphone: Microphone,
    private val downloads: Downloads,
    private val shelf: VoiceShelf,
    /** Closes the engines and calls the library's makeVoice. */
    private val make: suspend (samples: FloatArray, name: String, file: File) -> Unit,
    private val now: () -> Long = System::currentTimeMillis,
) {
    private val state = MutableStateFlow<OwnStep>(OwnStep.Start)
    val step: StateFlow<OwnStep> = state.asStateFlow()

    /** Nano or Turbo, as the person came from its list. The other one speaks if only that is there. */
    var preferred = Model.CHATTERBOX

    /** Fixed from the start of a recording on. */
    private var model: Model? = null

    private fun bestModel(): Model {
        val other = if (preferred == Model.TURBO) Model.CHATTERBOX else Model.TURBO
        return if (!isThere(preferred.download) && isThere(other.download)) other else preferred
    }

    private fun isThere(download: Download?) = downloads.states.value[download] == DownloadState.Ready

    /** Of Chatterbox and the voice maker. */
    val missing: List<Download>
        get() = listOfNotNull((model ?: bestModel()).download, Download.VOICE_MAKER).filterNot(::isThere)

    var recording: FloatArray? = null
        private set

    private var job: Job? = null

    /** What was missing at the start: the progress counts all of it, also what arrived during the recording. */
    private var wanted = emptyList<Download>()

    /** The downloads are started by the page's `get`. */
    fun start() {
        leave()
        model = bestModel()
        wanted = missing
        state.value = OwnStep.Read()
    }

    fun record() {
        if (state.value !is OwnStep.Read && state.value !is OwnStep.Listen) return
        recording = null
        state.value = OwnStep.Recording(0f)
        job = scope.launch(start = CoroutineStart.UNDISPATCHED) {
            val samples = microphone.record { seconds ->
                state.update { if (it is OwnStep.Recording) OwnStep.Recording(seconds) else it }
            }
            ensureActive()
            state.value = when {
                samples == null -> OwnStep.Read(OwnStep.Problem.NoSound)
                samples.size < MIN_RECORDING_SECONDS * RECORDING_RATE ->
                    OwnStep.Read(OwnStep.Problem.TooShort(samples.size / RECORDING_RATE))
                else -> {
                    recording = samples
                    OwnStep.Listen(samples.size.toFloat() / RECORDING_RATE)
                }
            }
        }
    }

    fun stop() = microphone.stop()

    fun make(name: String) {
        val samples = recording ?: return
        if (state.value !is OwnStep.Listen) return
        val id = "own-${now()}"
        val voice = Voice(Model.CHATTERBOX, id, name.trim(), "$id.cbv")
        val file = File(shelf.folder, "$id.cbv")
        wanted = (wanted + missing).distinct()
        job = scope.launch {
            waitForDownloads()
            state.value = OwnStep.Making(voice.label)
            try {
                make(samples, id, file)
                ensureActive()
                withContext(NonCancellable) { shelf.add(voice) }
                ensureActive()
                recording = null
                state.value = OwnStep.Ready(voice.copy(model = model ?: bestModel()))
            } catch (e: CancellationException) {
                // The person left: the library cannot be interrupted, so what it has made is deleted.
                withContext(NonCancellable) {
                    shelf.delete(voice)
                    file.delete()
                }
                throw e
            } catch (_: Exception) {
                recording = null
                state.value = OwnStep.Read(OwnStep.Problem.NoVoice)
            }
        }
    }

    /** Forgets the recording. */
    fun leave() {
        microphone.stop()
        job?.cancel()
        recording = null
        model = null
        state.value = OwnStep.Start
    }

    private suspend fun waitForDownloads() {
        downloads.states.first { states ->
            val isThere = wanted.all { states[it] == DownloadState.Ready }
            if (!isThere) {
                val received = wanted.sumOf {
                    when (val download = states[it]) {
                        DownloadState.Ready -> downloads.size(it)
                        is DownloadState.Running -> download.received
                        is DownloadState.Stopped -> download.received
                        else -> 0L
                    }
                }
                val isRunning = wanted.any { states[it] is DownloadState.Running }
                val held = if (isRunning) null else wanted.firstOrNull { states[it] != DownloadState.Ready }
                state.value = OwnStep.Downloading(
                    received, wanted.sumOf(downloads::size), held?.let { it to (states[it] ?: DownloadState.Absent) },
                )
            }
            isThere
        }
    }
}

/** Only with Chatterbox and the voice maker downloaded. The engine is closed first, to have its memory. */
suspend fun makeOwnVoice(context: Context, engines: Engines, samples: FloatArray, name: String, file: File) {
    engines.close()
    ChatterboxCloning.download(context).makeVoice(samples, RECORDING_RATE, name, file)
}
