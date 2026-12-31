package com.example.bokbokdemo

import android.app.Application
import android.content.Context
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.net.Uri
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.github.whyisitworking.bokbok.Accelerator
import io.github.whyisitworking.bokbok.BokbokException
import io.github.whyisitworking.bokbok.ChatterboxMethod
import io.github.whyisitworking.bokbok.SpeechResult
import io.github.whyisitworking.bokbok.SpeechState
import io.github.whyisitworking.bokbok.SpokenWord
import io.github.whyisitworking.bokbok.download.DownloadProgress
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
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
    var model by mutableStateOf<Model?>(null)
        private set
    var downloaded by mutableStateOf(emptySet<Model>())
        private set

    /** Null until the first bytes. */
    var progress by mutableStateOf<DownloadProgress?>(null)
        private set

    /** Each engine keeps its own. Chatterbox Nano is made for the GPU. */
    private var bokbokOptions by mutableStateOf(Options(Accelerator.CPU))
    private var chatterboxOptions by mutableStateOf(Options(Accelerator.GPU))
    var options
        get() = if (model?.isChatterbox == true) chatterboxOptions else bokbokOptions
        private set(value) {
            if (model?.isChatterbox == true) chatterboxOptions = value else bokbokOptions = value
        }

    /** The one that speaks: without a choice, that of the library for the voice. */
    val method get() = options.method
        ?: if (request.voice in ownVoices) ChatterboxMethod.ORIGINAL else ChatterboxMethod.BALANCED

    /** The names of the voices that the user has made. */
    var ownVoices by mutableStateOf(emptyList<String>())
        private set

    /** Those whose files cannot be read. They can only be deleted. */
    var damagedVoices by mutableStateOf(emptyList<String>())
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

    /** The latest timing on each accelerator, for the current [model], [request] and other options. */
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
    private var tts by mutableStateOf<Speaker?>(null)

    /** Can still speak if the download of another one is cancelled. */
    private var previous: Model? = null
    private var opening: Job? = null

    /** Not in a backup: whoever has these files can speak with the voices. */
    private val voiceFolder = File(app.noBackupFilesDir, "voices")
    private var speech: Job? = null

    init {
        findDownloaded()
        // Open the latest one at once if it is still there; if not, the user decides about the large download.
        downloaded.find { it.name == settings.getString("model", null) }?.let(::choose)
    }

    // Getting ready

    /** Opens the model, and downloads it before if necessary. Goes on where an earlier download stopped. */
    fun choose(model: Model) {
        if (!canChooseModel || !model.isSupported || isReady && model == this.model) return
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
        downloaded = Model.entries.filter { it.isDownloaded(app) }.toSet()
    }

    fun choose(accelerator: Accelerator) {
        if (!canChooseOptions || accelerator == options.accelerator) return
        options = options.copy(accelerator = accelerator)
        reopen()
    }

    fun chooseFast(isFast: Boolean) {
        if (!canChooseOptions || isFast == options.isFast) return
        options = options.copy(isFast = isFast)
        timings.clear()
        reopen()
    }

    fun choose(method: ChatterboxMethod) {
        if (!canChooseOptions || method == this.method) return
        options = options.copy(method = method)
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

    private fun open(model: Model) {
        opening?.cancel()
        opening = viewModelScope.launch {
            try {
                val tts = model.open(app, options, { progress = it }) {
                    close()
                    if (state != State.Ready) {
                        timings.clear()
                        state = State.Opening
                    }
                }
                this@SpeechModel.tts = tts
                if (model.isChatterbox) addOwnVoices(tts)
                noteOwnVoices()
                tts.warmUp()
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

    // Voices of the user's own

    /** The name is in the file, too. Here it is only for finding the file again, so it needs safe characters. */
    fun voiceFile(name: String) = File(voiceFolder, "${Uri.encode(name)}.cbv")

    /** As the library compares them, or stricter. */
    fun hasVoice(name: String) = tts?.voices.orEmpty().any { it.equals(name, ignoreCase = true) }

    /** One that cannot be read must not keep the others from speaking. */
    private suspend fun addOwnVoices(tts: Speaker) {
        val files = withContext(Dispatchers.IO) {
            voiceFolder.mkdirs()
            // Unfinished ones, from when the app was killed.
            voiceFolder.listFiles { file -> file.extension != "cbv" }?.forEach { it.delete() }
            voiceFolder.listFiles { file -> file.extension == "cbv" }.orEmpty().sortedBy { it.lastModified() }
        }
        damagedVoices = emptyList()
        for (file in files) {
            try {
                tts.addVoice(file)
            } catch (e: BokbokException.Engine) {
                val name = Uri.decode(file.nameWithoutExtension)
                damagedVoices += name
                error = "The voice $name cannot be used. ${e.message}"
            }
        }
    }

    private fun noteOwnVoices() {
        ownVoices = tts?.voices.orEmpty() - model?.voices.orEmpty().map { it.name }.toSet()
    }

    /** Takes a new voice from its [voiceFile], and chooses it. */
    suspend fun addVoice(name: String, file: File) {
        val tts = tts ?: return // then it is added when the engine is open
        try {
            tts.addVoice(file)
        } catch (e: BokbokException) {
            withContext(Dispatchers.IO) { file.delete() } // otherwise it would come back with the next start
            throw e
        }
        noteOwnVoices()
        damagedVoices -= name // its file has been replaced
        request = request.copy(voice = name)
    }

    /** For good. If the voice is speaking, that ends. */
    fun deleteVoice(name: String) {
        val tts = tts ?: return
        val isDamaged = name in damagedVoices
        if (name !in ownVoices && !isDamaged) return
        // First, so that a speech that ends early gets no timing.
        if (request.voice == name) request = request.copy(voice = tts.voices.first())
        viewModelScope.launch {
            error = null
            try {
                // First, since this also deletes what the library has computed of the voice.
                if (!isDamaged) tts.removeVoice(name)
                val isDeleted = withContext(Dispatchers.IO) { voiceFile(name).delete() }
                if (isDeleted) damagedVoices -= name else error = "The file of the voice $name could not be deleted."
            } catch (e: BokbokException) {
                error = e.message
            }
            noteOwnVoices()
        }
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
                val result = tts.speak(request) { word ->
                    spoken = request.text to word
                }
                Log.i("BokbokDemo", "$model $inUse $options $result")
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
    private fun reportGpuFailure(tts: Speaker) {
        if (options.accelerator == Accelerator.GPU && tts.accelerator == Accelerator.CPU && gpuProblem == null) {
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
