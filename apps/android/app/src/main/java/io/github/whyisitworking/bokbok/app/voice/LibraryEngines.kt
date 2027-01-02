package io.github.whyisitworking.bokbok.app.voice

import android.content.Context
import io.github.whyisitworking.bokbok.Accelerator
import io.github.whyisitworking.bokbok.BokbokException
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.ChatterboxMethod
import io.github.whyisitworking.bokbok.ChatterboxModel
import io.github.whyisitworking.bokbok.ChatterboxTts
import io.github.whyisitworking.bokbok.Precision
import io.github.whyisitworking.bokbok.SpeechPiece
import io.github.whyisitworking.bokbok.download.download
import io.github.whyisitworking.bokbok.download.isDownloaded
import io.github.whyisitworking.bokbok.fromAssets
import java.io.File
import kotlin.math.roundToLong
import kotlin.time.Duration
import kotlin.time.DurationUnit
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.emitAll
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** The engines of the library. @param voices The folder with the files of own voices. */
class LibraryEngines(context: Context, private val voices: File) : Engines {
    private val context = context.applicationContext
    private val mutex = Mutex()
    private var open: Pair<Key, LibraryEngine>? = null

    /** What an engine is opened with. A change of any of these needs another one. */
    private data class Key(
        val model: Model, val gpu: Boolean, val fast: Boolean = false, val method: Method? = null,
        val watermark: Boolean = false,
    )

    override suspend fun get(voice: Voice, options: EngineOptions): SpeechEngine = mutex.withLock {
        val key = if (voice.model.engine == EngineName.CHATTERBOX) {
            val method = if (voice.isOwn) Method.ORIGINAL else options.method
            Key(voice.model, options.gpu, method = method, watermark = options.watermark)
        } else {
            Key(voice.model, options.gpu, fast = options.fast)
        }
        open?.let { (current, engine) -> if (current == key) return@withLock engine }
        closeOpen()
        try {
            open(key)
        } catch (e: BokbokException) {
            throw fault(e)
        }
    }

    override suspend fun close() = mutex.withLock { closeOpen() }

    private fun closeOpen() {
        open?.second?.close()
        open = null
    }

    private suspend fun open(key: Key): LibraryEngine {
        val accelerator = if (key.gpu) Accelerator.GPU else Accelerator.CPU
        if (key.model.engine == EngineName.CHATTERBOX) {
            if (!ChatterboxTts.isSupported) throw EngineFault(EngineFault.Kind.UNSUPPORTED)
            val model = if (key.model == Model.TURBO) ChatterboxModel.TURBO else ChatterboxModel.NANO
            if (!model.isDownloaded(context)) throw EngineFault(EngineFault.Kind.MISSING)
            val files = model.download(context)
            val method = when (key.method!!) {
                Method.FAST -> ChatterboxMethod.FAST
                Method.BALANCED -> ChatterboxMethod.BALANCED
                Method.ORIGINAL -> ChatterboxMethod.ORIGINAL
            }
            return keep(key) {
                val tts = ChatterboxTts.open(
                    context, files, accelerator, method = method, watermark = key.watermark,
                    managesAudioFocus = false, cpuFallback = true,
                )
                LibraryEngine(
                    tts, voices, { tts.accelerator }, { tts.acceleratorProblem },
                    { text, voice, _ -> tts.stream(text, voice) }, tts::addVoice,
                )
            }
        }
        val model = BokbokModel.valueOf(key.model.name)
        val files = if (model == BokbokModel.PICO) {
            model.fromAssets(context)
        } else {
            if (!model.isDownloaded(context)) throw EngineFault(EngineFault.Kind.MISSING)
            model.download(context)
        }
        return keep(key) {
            val tts = BokbokTts.open(
                context, files, precision = if (key.fast) Precision.FAST else Precision.EXACT,
                accelerator = accelerator, managesAudioFocus = false, cpuFallback = true,
            )
            LibraryEngine(
                tts, voices, { tts.accelerator }, { tts.acceleratorProblem },
                { text, voice, speed -> tts.stream(text, voice, speed) }, null,
            )
        }
    }

    // Not cancellable: an engine lost at the last moment would never free its memory.
    private suspend fun keep(key: Key, make: suspend () -> LibraryEngine) =
        withContext(NonCancellable) { make().also { open = key to it } }
}

private class LibraryEngine(
    private val tts: AutoCloseable,
    private val voices: File,
    private val accelerator: () -> Accelerator,
    private val problem: () -> String?,
    private val speak: (text: String, voice: String, speed: Float) -> Flow<SpeechPiece>,
    private val addVoice: (suspend (File) -> Unit)?,
) : SpeechEngine, AutoCloseable by tts {
    private val adding = Mutex()
    private val added = mutableSetOf<String>()

    override val usesGpu get() = accelerator() == Accelerator.GPU
    override val gpuRefused get() = problem() != null

    override fun stream(text: String, voice: Voice, speed: Float): Flow<Piece> = flow {
        if (voice.isOwn) add(voice)
        emitAll(speak(text, voice.name, speed).map(::piece))
    }.catch { throw if (it is BokbokException) fault(it) else it }

    /** The library forgets own voices when it is closed, so each engine is given them once. */
    private suspend fun add(voice: Voice) = adding.withLock {
        if (voice.name !in added) {
            val file = File(voices, voice.file!!)
            if (!file.isFile) throw EngineFault(EngineFault.Kind.MISSING)
            addVoice!!(file)
            added += voice.name
        }
    }

    private fun piece(piece: SpeechPiece) =
        Piece(piece.samples, piece.words.map { Word(it.source, sample(it.start), sample(it.end)) })

    private fun sample(time: Duration) = (time.toDouble(DurationUnit.SECONDS) * SAMPLE_RATE).roundToLong()
}

private fun fault(e: BokbokException) = EngineFault(
    when (e) {
        is BokbokException.ModelMissing -> EngineFault.Kind.MISSING
        is BokbokException.ModelDamaged -> EngineFault.Kind.DAMAGED
        is BokbokException.Replaced, is BokbokException.Closed -> EngineFault.Kind.REPLACED
        is BokbokException.UnsupportedDevice -> EngineFault.Kind.UNSUPPORTED
        else -> EngineFault.Kind.OTHER
    },
    e,
)
