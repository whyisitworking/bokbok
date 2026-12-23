package com.example.kittendemo

import android.app.Application
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.job
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds

/** How long the library worked on a text. Playing the sound is not counted. */
data class Timing(val audio: Duration, val computing: Duration, val firstAudio: Duration) {
    val timesRealTime get() = audio / computing
}

private operator fun Timing?.plus(piece: Piece) = Timing(
    audio = (this?.audio ?: Duration.ZERO) + (piece.samples.size.toDouble() / KittenTts.SAMPLE_RATE).seconds,
    computing = (this?.computing ?: Duration.ZERO) + piece.computing,
    firstAudio = this?.firstAudio ?: piece.computing,
)

/** What to say. */
data class Request(
    val text: String = "Hello there. This is Kitten, speaking from an Android phone.",
    val voice: String = "",
    val speed: Float = 1f,
    val fast: Boolean = false,
)

class SpeechModel(private val app: Application) : AndroidViewModel(app) {
    var backend by mutableStateOf(Backend.CPU)
        private set
    var voices by mutableStateOf(emptyList<String>())
        private set
    var isSpeaking by mutableStateOf(false)
        private set
    var message by mutableStateOf<String?>(null)
        private set

    /** The latest timing on each backend, for the current [request]. */
    val timings = mutableStateMapOf<Backend, Timing>()

    private var currentRequest by mutableStateOf(Request())
    var request
        get() = currentRequest
        set(value) {
            if (value != currentRequest) timings.clear()
            currentRequest = value
        }

    val canSpeak get() = voices.isNotEmpty() && request.text.isNotBlank()

    private var tts: KittenTts? = null
    private val player = AudioPlayer(app)
    private var speech: Job? = null

    /** The backend whose timing is still growing. */
    private var computing: Backend? = null

    init {
        viewModelScope.launch {
            try {
                val tts = KittenTts.open(File(unpackModels(), "nano"))
                this@SpeechModel.tts = tts
                voices = tts.voices
                request = request.copy(voice = voices.first())
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                message = e.message
            }
        }
    }

    fun choose(backend: Backend) {
        this.backend = backend
        message = null
    }

    fun speak() {
        val tts = tts ?: return
        if (!canSpeak || isSpeaking) return
        isSpeaking = true
        message = null
        timings.remove(backend)
        val (request, backend) = request to backend
        val previous = speech
        speech = viewModelScope.launch {
            val job = coroutineContext.job
            try {
                // One that was stopped ends with the piece it is computing. Not cancellable, or a third would not wait
                // for the first.
                withContext(NonCancellable) { previous?.join() }
                tts.setFast(request.fast)
                val problem = tts.use(backend)
                if (problem != null) message = "Vulkan is not available, so the CPU did it: $problem"
                val inUse = if (problem == null) backend else Backend.CPU
                val speech = tts.speak(request.text, request.voice, request.speed)
                player.play(timed(speech, request, inUse), onInterrupted = { if (job === this@SpeechModel.speech) stop() })
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                dropPartialTiming()
                message = e.message
            } finally {
                if (job === this@SpeechModel.speech) isSpeaking = false
            }
        }
    }

    fun stop() {
        dropPartialTiming()
        speech?.cancel()
        isSpeaking = false
    }

    private fun dropPartialTiming() {
        computing?.let { timings.remove(it) }
        computing = null
    }

    /** The samples of a speech, whose timing goes into [timings] on the way. */
    private fun timed(speech: Flow<Piece>, request: Request, inUse: Backend): Flow<FloatArray> = flow {
        var timing: Timing? = null
        var backend: Backend? = inUse // null once it has changed on the way, and the timing means nothing
        withContext(Dispatchers.Main) { computing = inUse }
        speech.collect { piece ->
            val total = timing + piece
            if (piece.backend != backend) backend = null
            timing = total
            val shown = backend
            withContext(Dispatchers.Main) {
                if (shown == null) {
                    timings.remove(inUse)
                    message = "Vulkan failed on the way, and the CPU took over. There is no timing for such a mix."
                } else if (request == this@SpeechModel.request) { // else the settings have changed since
                    timings[shown] = total
                }
            }
            emit(piece.samples)
        }
        withContext(Dispatchers.Main) { computing = null }
        Log.i("KittenDemo", "${backend ?: "mixed"} fast=${request.fast} $timing")
    }

    /** The library opens files by path, so they are copied out of the APK when the app starts for the first time. */
    private suspend fun unpackModels(): File = unpacking.withLock {
        withContext(Dispatchers.IO) {
            val installed = app.packageManager.getPackageInfo(app.packageName, 0).lastUpdateTime
            val models = File(app.noBackupFilesDir, "models-$installed")
            if (!models.exists()) {
                app.noBackupFilesDir.listFiles { file -> file.name.startsWith("models-") }?.forEach { it.deleteRecursively() }
                val partial = File(app.noBackupFilesDir, "models-partial").apply { mkdirs() }
                for (name in app.assets.list("models").orEmpty()) {
                    app.assets.open("models/$name").use { from ->
                        File(partial, name).outputStream().use { to ->
                            from.copyTo(to)
                            to.fd.sync() // before the rename, which says that all is there
                        }
                    }
                }
                check(partial.renameTo(models)) { "Cannot store the model files." }
            }
            models
        }
    }

    override fun onCleared() {
        tts?.close()
    }

    private companion object {
        /** A model from before may still be copying when the app is opened again. */
        val unpacking = Mutex()
    }
}
