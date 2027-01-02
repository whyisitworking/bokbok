package com.example.bokbokdemo

import android.content.Context
import io.github.whyisitworking.bokbok.Accelerator
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.BokbokVoice
import io.github.whyisitworking.bokbok.ChatterboxMethod
import io.github.whyisitworking.bokbok.ChatterboxModel
import io.github.whyisitworking.bokbok.ChatterboxTts
import io.github.whyisitworking.bokbok.InterruptionBehavior
import io.github.whyisitworking.bokbok.Precision
import io.github.whyisitworking.bokbok.SpeechResult
import io.github.whyisitworking.bokbok.SpeechState
import io.github.whyisitworking.bokbok.SpokenWord
import io.github.whyisitworking.bokbok.download.DownloadProgress
import io.github.whyisitworking.bokbok.download.deleteDownload
import io.github.whyisitworking.bokbok.download.download
import io.github.whyisitworking.bokbok.download.downloadSize
import io.github.whyisitworking.bokbok.download.isDownloaded
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.collect
import java.io.File

/** The models of both engines of the library. An app that needs only one engine can call it directly. */
enum class Model(
    val title: String, private val bokbok: BokbokModel?, private val chatterbox: ChatterboxModel? = null,
) {
    PICO("KittenTTS pico", BokbokModel.PICO),
    NANO("KittenTTS nano", BokbokModel.NANO),
    MINI("KittenTTS mini", BokbokModel.MINI),
    KOKORO("Kokoro", BokbokModel.KOKORO),
    CHATTERBOX_NANO("Chatterbox Nano, expressive", null, ChatterboxModel.NANO),
    CHATTERBOX_TURBO("Chatterbox Turbo, larger, slower", null, ChatterboxModel.TURBO);

    val isChatterbox get() = chatterbox != null
    val voices: List<BokbokVoice> get() = bokbok?.voices ?: chatterbox!!.voices
    val downloadSize get() = bokbok?.downloadSize ?: chatterbox!!.downloadSize

    /** Chatterbox needs a processor with ARMv8.2. */
    val isSupported get() = if (isChatterbox) ChatterboxTts.isSupported else BokbokTts.isSupported

    fun isDownloaded(context: Context) =
        bokbok?.isDownloaded(context) ?: chatterbox!!.isDownloaded(context)

    suspend fun deleteDownload(context: Context) =
        if (bokbok != null) bokbok.deleteDownload(context) else chatterbox!!.deleteDownload(context)

    /** Brings the files, which returns at once if they are there, and then opens the engine. */
    suspend fun open(
        context: Context, options: Options, onProgress: (DownloadProgress) -> Unit, onDownloaded: () -> Unit,
    ): Speaker {
        if (bokbok != null) {
            val files = bokbok.download(context, onProgress = onProgress)
            onDownloaded()
            val precision = if (options.isFast) Precision.FAST else Precision.EXACT
            return BokbokSpeaker(BokbokTts.open(
                context, files, precision = precision, accelerator = options.accelerator,
                cpuFallback = true, interruptions = InterruptionBehavior.PAUSE,
            ))
        }
        val files = chatterbox!!.download(context, onProgress = onProgress)
        onDownloaded()
        return ChatterboxSpeaker(ChatterboxTts.open(
            context, files, options.accelerator, options.method, cpuFallback = true,
            interruptions = InterruptionBehavior.PAUSE,
        ))
    }
}

/**
 * What an engine is opened with. [isFast] is not for Chatterbox, and [method] for nothing else: without one, the
 * voice decides.
 */
data class Options(
    val accelerator: Accelerator, val isFast: Boolean = false, val method: ChatterboxMethod? = null,
)

/** What the app needs of an engine. */
interface Speaker : AutoCloseable {
    val voices: List<String>
    val accelerator: Accelerator
    val acceleratorProblem: String?
    val state: StateFlow<SpeechState>

    suspend fun speak(request: Request, onWord: (SpokenWord) -> Unit): SpeechResult

    /** Computes a short text silently: the first speech after opening is slower than the rest. */
    suspend fun warmUp()
    fun pause()
    suspend fun resume(): Boolean

    // Only Chatterbox speaks with voices of the user's own.
    suspend fun addVoice(file: File): Unit = throw UnsupportedOperationException()
    suspend fun removeVoice(name: String): Unit = throw UnsupportedOperationException()
}

private class BokbokSpeaker(private val tts: BokbokTts) : Speaker, AutoCloseable by tts {
    override val voices get() = tts.voices
    override val accelerator get() = tts.accelerator
    override val acceleratorProblem get() = tts.acceleratorProblem
    override val state get() = tts.state
    override suspend fun speak(request: Request, onWord: (SpokenWord) -> Unit) =
        tts.speak(request.text, request.voice, request.speed, onWord)
    override suspend fun warmUp() = tts.stream("Hello there.").collect()
    override fun pause() = tts.pause()
    override suspend fun resume() = tts.resume()
}

/** It has one speed. */
private class ChatterboxSpeaker(private val tts: ChatterboxTts) : Speaker, AutoCloseable by tts {
    override val voices get() = tts.voices
    override val accelerator get() = tts.accelerator
    override val acceleratorProblem get() = tts.acceleratorProblem
    override val state get() = tts.state
    override suspend fun speak(request: Request, onWord: (SpokenWord) -> Unit) =
        tts.speak(request.text, request.voice, onWord = onWord)
    override suspend fun warmUp() = tts.stream("Hello there.").collect()
    override fun pause() = tts.pause()
    override suspend fun resume() = tts.resume()
    override suspend fun addVoice(file: File) = tts.addVoice(file)
    override suspend fun removeVoice(name: String) = tts.removeVoice(name)
}
