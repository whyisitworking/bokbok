package io.github.whyisitworking.bokbok.app.save

import android.content.Context
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.play.MadeSound
import io.github.whyisitworking.bokbok.app.play.SpeechPlayer
import io.github.whyisitworking.bokbok.app.text.splitSentences
import io.github.whyisitworking.bokbok.app.voice.SAMPLE_RATE
import java.io.FileOutputStream
import java.io.IOException
import java.util.concurrent.atomic.AtomicReference
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.withContext

private const val BLOCK = 8192
private const val SUGGESTED = 40
internal const val SAVE_WORK = "save"

class AppSaver(
    private val player: SpeechPlayer,
    private val fallbackName: String,
    /** Starts the worker, which calls [run]. */
    private val launch: () -> Unit,
    /** Stops it. */
    private val halt: () -> Unit,
    private val create: (name: String, extension: String) -> DownloadFolder.Target,
    private val writer: (DownloadFolder.Target, m4a: Boolean) -> AudioWriter,
    private val writeText: (DownloadFolder.Target, String) -> Unit,
    /** The name, or one like it that is free with each of the extensions. */
    private val freeName: (name: String, extensions: List<String>) -> String = { name, _ -> name },
) : Saver {
    override val state: StateFlow<SaveState> field = MutableStateFlow<SaveState>(SaveState.None)
    private val waiting = AtomicReference<Pair<SaveRequest, String>?>(null)

    override fun start(request: SaveRequest, text: String) {
        if (state.value is SaveState.Making) return
        state.value = SaveState.Making(Duration.ZERO, Duration.ZERO)
        waiting.set(request to text)
        launch()
    }

    override fun cancel() {
        halt()
        // A worker that has not begun will not say that it stopped.
        if (waiting.getAndSet(null) != null) state.value = SaveState.None
    }

    override fun dismiss() {
        if (state.value !is SaveState.Making) state.value = SaveState.None
    }

    suspend fun run() {
        val (request, text) = waiting.getAndSet(null) ?: return
        val targets = mutableListOf<DownloadFolder.Target>()
        var made = Duration.ZERO
        var total = Duration.ZERO
        try {
            val sound = player.makeAll { nowMade, nowTotal ->
                made = nowMade
                total = nowTotal
                state.value = SaveState.Making(nowMade, nowTotal)
            }
            state.value = write(request, text, sound, targets)
        } catch (e: CancellationException) {
            targets.forEach { it.remove() }
            state.value = SaveState.None
            throw e
        } catch (e: IOException) {
            targets.forEach { it.remove() }
            state.value = SaveState.Full(made, total)
        } catch (e: Exception) {
            // An EngineFault, or a codec that gave up: the sheet must not stay at "Saving".
            targets.forEach { it.remove() }
            state.value = SaveState.Failed
        } finally {
            player.unlock()
        }
    }

    private suspend fun write(
        request: SaveRequest, text: String, sound: MadeSound, targets: MutableList<DownloadFolder.Target>,
    ): SaveState.Done = withContext(Dispatchers.IO) {
        val extension = if (request.m4a) "m4a" else "wav"
        var wanted = cleanFileName(request.name, fallbackName)
        // The audio and its captions are found by their name, so it has to be free for both.
        if (request.captions) wanted = freeName(wanted, listOf(extension, "srt"))
        val audio = create(wanted, extension)
        targets += audio
        var samples = 0L
        writer(audio, request.m4a).use { writer ->
            val block = ShortArray(BLOCK)
            for (sentence in 0 until sound.sentences) {
                var from = 0
                while (true) {
                    ensureActive()
                    val count = sound.read(sentence, from, block)
                    if (count == 0) break
                    writer.write(block, count)
                    from += count
                }
                samples += from
            }
            writer.finish()
        }
        val lines = if (request.captions) captions(text, sound) else ""
        ensureActive()
        // Android may add a number to the name as late as here, and the captions have to have the same one.
        val address = audio.show()
        val name = audio.name
        val captions = if (lines.isEmpty()) null else create(name, "srt").let {
            targets += it
            writeText(it, lines)
            it.show()
        }
        SaveState.Done(name, request.m4a, (samples.toDouble() / SAMPLE_RATE).seconds, address, captions)
    }

    /** One that cannot be removed must not keep the other, nor hide why saving failed. */
    private fun DownloadFolder.Target.remove() {
        runCatching { delete() }
    }
}

fun appSaver(context: Context, player: SpeechPlayer): AppSaver {
    val app = context.applicationContext
    val folder = DownloadFolder(app)
    return AppSaver(
        player,
        app.getString(R.string.untitled),
        launch = {
            WorkManager.getInstance(app)
                .enqueueUniqueWork(SAVE_WORK, ExistingWorkPolicy.REPLACE, OneTimeWorkRequestBuilder<SaveWorker>().build())
        },
        halt = { WorkManager.getInstance(app).cancelUniqueWork(SAVE_WORK) },
        create = folder::create,
        writer = { target, m4a -> if (m4a) M4aWriter(target.file) else WavWriter(target.file) },
        // Not closed here: the target closes its file.
        writeText = { target, text -> FileOutputStream(target.file.fileDescriptor).write(text.toByteArray()) },
        freeName = folder::freeName,
    )
}

/** "Welcome back to the channel" for a text that begins so: the first sentence without its mark, at most 40 characters, cut at a word. */
fun suggestedName(text: String): String {
    val first = splitSentences(text).firstOrNull() ?: return ""
    var name = text.substring(first).trim().trimEnd('.', '!', '?', '…')
    if (name.length > SUGGESTED) {
        val space = name.lastIndexOf(' ', SUGGESTED)
        val end = when {
            space > 0 -> space
            name[SUGGESTED - 1].isHighSurrogate() -> SUGGESTED - 1
            else -> SUGGESTED
        }
        name = name.substring(0, end)
    }
    return name.trimEnd(' ', ',', ';', ':')
}
