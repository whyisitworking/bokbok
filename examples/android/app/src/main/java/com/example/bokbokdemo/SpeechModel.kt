package com.example.bokbokdemo

import android.app.Application
import android.content.Context
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.github.whyisitworking.bokbok.Accelerator
import io.github.whyisitworking.bokbok.BokbokException
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.InterruptionBehavior
import io.github.whyisitworking.bokbok.Precision
import io.github.whyisitworking.bokbok.SpeechResult
import io.github.whyisitworking.bokbok.SpeechState
import io.github.whyisitworking.bokbok.SpokenWord
import io.github.whyisitworking.bokbok.download.DownloadProgress
import io.github.whyisitworking.bokbok.download.deleteDownload
import io.github.whyisitworking.bokbok.download.download
import io.github.whyisitworking.bokbok.download.isDownloaded
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.time.Duration

/** What to say. */
data class Request(
    val text: String = "Hello there. This is Bokbok, speaking from an Android phone.",
    val voice: String = "",
    val speed: Float = 1f,
)

sealed interface State {
    data object NoModel : State
    data object Downloading : State
    data class Failed(val message: String) : State

    /** The files are of no use, and have to be downloaded again. */
    data class Damaged(val message: String) : State
    data object Opening : State

    /** Stays while another option is being opened. */
    data object Ready : State
}

/** Gets a model onto the device, and speaks with it. */
class SpeechModel(private val app: Application) : AndroidViewModel(app) {
    var state by mutableStateOf<State>(State.NoModel)
        private set

    /** The model that speaks, or that is on its way. */
    var model by mutableStateOf<BokbokModel?>(null)
        private set
    var downloaded by mutableStateOf(emptySet<BokbokModel>())
        private set

    /** Null until the first bytes. */
    var progress by mutableStateOf<DownloadProgress?>(null)
        private set
    var accelerator by mutableStateOf(Accelerator.CPU)
        private set
    var isFast by mutableStateOf(false)
        private set
    var isSpeaking by mutableStateOf(false)
        private set

    /** By the button, by headphones, or by the system, for example for a call. Then [isSpeaking] too. */
    var isPaused by mutableStateOf(false)
        private set
    var error by mutableStateOf<String?>(null)
        private set

    /** The text that is being spoken, which may not be the one of [request] any more, and the word that is heard. */
    var spoken by mutableStateOf<Pair<String, SpokenWord>?>(null)
        private set

    /** Why the CPU speaks although the GPU was chosen. */
    var gpuProblem by mutableStateOf<String?>(null)
        private set

    /** The latest timing on each accelerator, for the current [model], [request] and precision. */
    val timings = mutableStateMapOf<Accelerator, SpeechResult>()

    private var currentRequest by mutableStateOf(Request())
    var request
        get() = currentRequest
        set(value) {
            if (value != currentRequest) timings.clear()
            currentRequest = value
        }

    /** Not while another engine is being opened. */
    val isReady get() = state == State.Ready && tts != null
    val canSpeak get() = isReady && request.text.isNotBlank()
    val canChooseOptions get() = isReady && !isSpeaking

    /** Not while another one is on its way. */
    val canChooseModel get() = when (state) {
        State.Downloading, State.Opening -> false
        State.Ready -> canChooseOptions
        else -> true
    }

    private val settings = app.getSharedPreferences("demo", Context.MODE_PRIVATE)
    private var tts by mutableStateOf<BokbokTts?>(null)

    /** Can still speak if the download of another one is cancelled. */
    private var previous: BokbokModel? = null
    private var opening: Job? = null
    private var speech: Job? = null

    init {
        findDownloaded()
        // Open the latest one at once if it is still there; if not, the user decides about the large download.
        downloaded.find { it.name == settings.getString("model", null) }?.let(::choose)
    }

    // Getting ready

    /** Opens the model, and downloads it before if necessary. Goes on where an earlier download stopped. */
    fun choose(model: BokbokModel) {
        if (!canChooseModel || isReady && model == this.model) return
        previous = this.model.takeIf { isReady }
        this.model = model
        progress = null
        state = if (model in downloaded) State.Opening else State.Downloading
        open(model)
    }

    fun cancelDownload() {
        if (state != State.Downloading) return
        opening?.cancel()
        model = previous
        state = if (previous == null) State.NoModel else State.Ready
    }

    private fun findDownloaded() {
        downloaded = BokbokModel.entries.filter { it.isDownloaded(app) }.toSet()
    }

    fun choose(accelerator: Accelerator) {
        if (!canChooseOptions || accelerator == this.accelerator) return
        this.accelerator = accelerator
        reopen()
    }

    fun chooseFast(isFast: Boolean) {
        if (!canChooseOptions || isFast == this.isFast) return
        this.isFast = isFast
        timings.clear()
        reopen()
    }

    /** The options belong to an open engine, so another option needs another engine. */
    private fun reopen() {
        val model = model ?: return
        findDownloaded()
        if (model !in downloaded) {
            close()
            this.model = null
            state = State.NoModel // `download` below would fetch the files without asking
            return
        }
        close()
        open(model)
    }

    /** Before the next engine, which needs the memory. */
    private fun close() {
        tts?.close()
        tts = null
        gpuProblem = null
        error = null
    }

    private fun open(model: BokbokModel) {
        opening?.cancel()
        opening = viewModelScope.launch {
            try {
                // Returns at once if the files are there.
                val files = model.download(app) { progress = it }
                close()
                if (state != State.Ready) {
                    timings.clear()
                    state = State.Opening
                }
                val tts = BokbokTts.open(
                    app, files, precision = if (isFast) Precision.FAST else Precision.EXACT, accelerator = accelerator,
                    interruptions = InterruptionBehavior.PAUSE,
                )
                this@SpeechModel.tts = tts
                tts.stream("Hello there.").collect() // silent: the first speech after opening is slower than the rest
                gpuProblem = tts.acceleratorProblem?.let { "The GPU is not available, so the CPU speaks: $it" }
                val voices = tts.voices
                if (request.voice !in voices) request = request.copy(voice = voices.first())
                state = State.Ready
                settings.edit().putString("model", model.name).apply()
            } catch (e: BokbokException.ModelDamaged) {
                dropDamaged(e)
            } catch (e: BokbokException) {
                state = State.Failed(e.message.orEmpty())
            }
            findDownloaded()
        }
    }

    /** Some damage shows when the model is opened, and some only when it speaks. To the end, also after [stop]. */
    private suspend fun dropDamaged(error: BokbokException.ModelDamaged) = withContext(NonCancellable) {
        tts?.close()
        tts = null
        // Otherwise the next download would find these files, and return them again.
        try {
            model?.deleteDownload(app)
        } catch (_: BokbokException.Storage) {
            // Then the next download ends here again.
        }
        findDownloaded()
        state = State.Damaged(error.message.orEmpty())
    }

    // Speaking

    fun speak() {
        val tts = tts ?: return
        if (!canSpeak || isSpeaking) return
        isSpeaking = true
        error = null
        reportGpuFailure(tts)
        val request = request
        val inUse = tts.accelerator // the CPU if there is no GPU
        speech = viewModelScope.launch {
            val session = mediaSession()
            val watching = launch {
                tts.state.collect {
                    isPaused = it == SpeechState.PAUSED
                    session.setPlaybackState(playbackState(isPaused))
                }
            }
            try {
                val result = tts.speak(request.text, request.voice, request.speed) { word ->
                    spoken = request.text to word
                }
                Log.i("BokbokDemo", "$inUse fast=$isFast $result")
                // Not if the GPU failed on the way, or if the text or the voice has changed since.
                val isCurrent = result.accelerator == inUse && request == this@SpeechModel.request
                if (result.audio > Duration.ZERO && isCurrent) timings[inUse] = result
            } catch (_: BokbokException.Replaced) {
                // A newer text. Nothing to explain either.
            } catch (e: BokbokException.ModelDamaged) {
                dropDamaged(e)
            } catch (e: BokbokException) {
                error = e.message
            } finally {
                watching.cancel()
                isPaused = false
                session.release()
                reportGpuFailure(tts)
                spoken = null
                isSpeaking = false
            }
        }
    }

    /**
     * Gets the buttons of headphones while the app speaks, or is paused. Some headphones press pause when they are taken
     * out of the ears: they stay connected, so the library does not notice.
     */
    private fun mediaSession() = MediaSession(app, "BokbokDemo").apply {
        setCallback(object : MediaSession.Callback() {
            override fun onPlay() = resume()
            override fun onPause() = pause()
            override fun onStop() = stop()
        })
        isActive = true
    }

    /** Tells which of the callbacks above a button calls. */
    private fun playbackState(isPaused: Boolean): PlaybackState {
        val action = if (isPaused) PlaybackState.ACTION_PLAY else PlaybackState.ACTION_PAUSE
        val state = if (isPaused) PlaybackState.STATE_PAUSED else PlaybackState.STATE_PLAYING
        return PlaybackState.Builder()
            .setActions(action or PlaybackState.ACTION_PLAY_PAUSE or PlaybackState.ACTION_STOP)
            .setState(state, PlaybackState.PLAYBACK_POSITION_UNKNOWN, if (isPaused) 0f else 1f)
            .build()
    }

    fun pause() {
        tts?.pause()
    }

    /** Stays paused if the system refuses the sound, for example during a call. The button can be pressed again. */
    fun resume() {
        viewModelScope.launch { tts?.resume() }
    }

    /** After every speech, however it ended, and before the next: a piece that was stopped may still fail later. */
    private fun reportGpuFailure(tts: BokbokTts) {
        if (accelerator == Accelerator.GPU && tts.accelerator == Accelerator.CPU && gpuProblem == null) {
            gpuProblem = "The GPU failed on the way, and the CPU took over."
            timings -= Accelerator.GPU
        }
    }

    /** Cancelled and not `tts.stop()`, which would return the timing of a part. */
    fun stop() {
        speech?.cancel()
    }

    override fun onCleared() {
        tts?.close()
    }
}
