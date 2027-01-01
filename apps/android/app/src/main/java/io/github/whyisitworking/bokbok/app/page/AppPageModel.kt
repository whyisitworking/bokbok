package io.github.whyisitworking.bokbok.app.page

import android.database.sqlite.SQLiteException
import io.github.whyisitworking.bokbok.app.books.FileReader
import io.github.whyisitworking.bokbok.app.books.ReadFile
import io.github.whyisitworking.bokbok.app.data.Item
import io.github.whyisitworking.bokbok.app.data.Library
import io.github.whyisitworking.bokbok.app.data.Preferences
import io.github.whyisitworking.bokbok.app.data.VoiceShelf
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.Downloads
import io.github.whyisitworking.bokbok.app.downloads.download
import io.github.whyisitworking.bokbok.app.play.Cause
import io.github.whyisitworking.bokbok.app.play.Phase
import io.github.whyisitworking.bokbok.app.play.PlayerState
import io.github.whyisitworking.bokbok.app.play.SleepTimer
import io.github.whyisitworking.bokbok.app.play.SpeechPlayer
import io.github.whyisitworking.bokbok.app.text.looksEnglish
import io.github.whyisitworking.bokbok.app.text.sentenceAt
import io.github.whyisitworking.bokbok.app.text.splitSentences
import io.github.whyisitworking.bokbok.app.voice.DEFAULT_VOICE
import io.github.whyisitworking.bokbok.app.voice.EngineFault
import io.github.whyisitworking.bokbok.app.voice.EngineOptions
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import io.github.whyisitworking.bokbok.app.voice.builtInVoices
import io.github.whyisitworking.bokbok.app.voice.findVoice
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

private const val TYPING_MILLIS = 400L
private const val PLACE_MILLIS = 5_000L
private val ADDRESS = Regex("""^https?://\S+$""")

class AppPageModel(
    private val scope: CoroutineScope,
    private val library: Library,
    private val shelf: VoiceShelf,
    private val preferences: Preferences,
    private val player: SpeechPlayer,
    private val sleep: SleepTimer,
    private val downloads: Downloads,
    private val reader: FileReader,
    private val sampleText: String,
) : PageModel {
    private val page = MutableStateFlow(PageState(voice = chosenVoice(), speed = preferences.choices.value.speed))
    override val state = page.asStateFlow()

    /** What reads or writes the disk runs one after the other, so that quick taps keep their order. */
    private val queue = Channel<suspend () -> Unit>(Channel.UNLIMITED)

    // What is on the page, as the queue knows it. Only jobs of the queue change these.
    private var itemId: Long? = null
    private var isBook = false
    private var draft = ""
    private var stored = ""
    private var playerText = ""
    private var edited = false
    /** Rises when another page is shown, so that what was meant for the one before is dropped. */
    private var pages = 0

    private var cursor = 0
    private var typing: Job? = null
    private var placing: Job? = null
    private var isPlaceDue = false

    private var previous: Long? = null
    private var toldGpu = false
    private val offered = mutableMapOf<Download, Voice>()
    private val mobile = mutableMapOf<Download, Boolean>()
    /** Closed by the person, but perhaps not yet gone from [Downloads.states]. */
    private val dismissed = mutableSetOf<Download>()

    private val isLocked get() = player.state.value.isLocked

    init {
        enqueue { start() }
        scope.launch {
            for (job in queue) {
                try {
                    job()
                } catch (e: IOException) {
                    // A full phone or a lost file must not end the app. What was not stored is tried again.
                    if (e !is FileNotFoundException) tellFull()
                } catch (e: SQLiteException) {
                    tellFull()
                }
            }
        }
        watchPlayer()
        watchDownloads()
        watchShelf()
    }

    override fun newText() {
        if (isLocked) return
        val shown = page.value.item
        val at = player.state.value.sentence
        val from = ++pages
        // The page is empty at once: what is typed next must not be taken for a change of the old text.
        page.update { it.copy(item = null, text = "", isEditing = true, chapters = emptyList(), tellsSpeed = false) }
        enqueue {
            if (!leave(from, at)) {
                page.update { it.copy(item = shown, text = draft) }
                return@enqueue
            }
            val old = itemId.takeIf { draft.isNotBlank() }
            itemId = null
            isBook = false
            draft = ""
            stored = ""
            edited = false
            preferences.change { it.copy(openItem = null) }
            val voice = chosenVoice()
            val speed = preferences.choices.value.speed
            if (playerText != "") {
                playerText = ""
                player.open("", voice, speed)
            }
            // It may have been deleted in Recent while it was open.
            val isKept = old != null && library.recent.first().any { it.id == old }
            if (isKept) previous = old
            page.update {
                it.copy(
                    item = null, voice = voice, speed = speed, isEnglish = true,
                    notice = if (isKept) Notice.LastTextInRecent else it.notice,
                )
            }
        }
    }

    override fun typed(text: String, cursor: Int) {
        if (isLocked || page.value.item?.isBook == true) return
        this.cursor = cursor
        page.update { it.copy(text = text, tellsSpeed = it.tellsSpeed && text == it.text) }
        val into = pages
        enqueue {
            if (into != pages || isBook) return@enqueue
            if (replaces(draft, text)) {
                save()
                itemId = null
            }
            draft = text
        }
        typing?.cancel()
        typing = scope.launch {
            delay(TYPING_MILLIS)
            enqueue { flush() }
        }
    }

    override fun edit() {
        if (isLocked) return
        enqueue {
            if (isBook) return@enqueue
            player.pause()
            cursor = splitSentences(draft).getOrNull(player.state.value.sentence)?.first ?: 0
            edited = true
            page.update { it.copy(isEditing = true) }
        }
    }

    override fun playOrPause() {
        if (isLocked) return
        enqueue {
            if (player.state.value.phase.isRunning) {
                player.pause()
                return@enqueue
            }
            val wasEdited = edited
            edited = false
            if (wasEdited && draft.isNotBlank()) {
                val sentence = splitSentences(draft).sentenceAt(cursor)
                if (draft != playerText) {
                    flush(sentence)
                } else {
                    flush()
                    player.jumpTo(sentence)
                }
            } else {
                flush()
            }
            if (draft.isNotBlank()) play()
        }
    }

    override fun open(id: Long) {
        if (isLocked) return
        val from = pages
        val at = player.state.value.sentence
        enqueue {
            if (id == itemId) return@enqueue
            if (leave(from, at)) load(id)
        }
    }

    override fun openText(text: String, playsAtOnce: Boolean) {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return
        val from = pages
        val at = player.state.value.sentence
        enqueue {
            if (ADDRESS.matches(trimmed)) {
                if (!isLocked) page.update { it.copy(sheet = Sheet.OnlyLink) }
            } else if (isLocked) {
                library.addText(trimmed)
            } else {
                if (!leave(from, at)) return@enqueue
                val old = itemId.takeIf { draft.isNotBlank() }
                load(library.addText(trimmed))
                if (playsAtOnce) play()
                // After play(), which takes this notice away.
                if (old != null) {
                    previous = old
                    page.update { it.copy(notice = Notice.LastTextInRecent) }
                }
            }
        }
    }

    override fun openFile(file: File, name: String) {
        val from = pages
        val at = player.state.value.sentence
        enqueue {
            try {
                if (!isLocked) {
                    page.update { it.copy(opening = name) }
                    player.pause()
                    if (!leave(from, at)) return@enqueue
                }
                when (val read = reader.read(file, name)) {
                    is ReadFile.Text -> keep(library.addText(read.text))
                    is ReadFile.Book -> keep(library.addBook(read.title, read.chapters))
                    ReadFile.NoText -> tell(Sheet.NoText(name))
                    ReadFile.Locked -> tell(Sheet.LockedBook)
                    ReadFile.Unreadable -> tell(Sheet.Unreadable(name))
                }
            } finally {
                file.delete()
                page.update { it.copy(opening = null) }
            }
        }
    }

    override fun openChapter(chapter: Int) {
        if (isLocked) return
        enqueue {
            val id = itemId
            if (id == null || !isBook) return@enqueue
            library.update(id) { it.copy(chapter = chapter, sentence = 0) }
            load(id)
        }
    }

    override fun choose(voice: Voice) {
        if (isLocked) return
        enqueue {
            val id = itemId
            if (id != null && isBook) {
                library.update(id) { it.copy(voice = voice.key) }
            } else {
                preferences.change { it.copy(voice = voice.key) }
            }
            page.update { it.copy(voice = voice, sheet = null, tellsSpeed = false) }
            player.setVoice(voice)
        }
    }

    override fun setSpeed(speed: Float) {
        if (isLocked) return
        enqueue {
            val id = itemId
            if (id != null && isBook) {
                library.update(id) { it.copy(speed = speed) }
            } else {
                preferences.change { it.copy(speed = speed) }
            }
            page.update { it.copy(speed = speed, tellsSpeed = false) }
            player.setSpeed(speed)
        }
    }

    override fun setOptions(options: EngineOptions) {
        if (isLocked) return
        preferences.change { it.copy(options = options) }
        page.update { it.copy(tellsSpeed = false) }
        player.setOptions(options)
    }

    override fun get(download: Download, voice: Voice?) {
        if (isLocked) return
        if (downloads.isOnWifi()) {
            fetch(download, voice, mobileToo = false)
        } else {
            page.update { it.copy(sheet = Sheet.MobileData(listOf(download), voice)) }
        }
    }

    override fun getAnyway(downloads: List<Download>, voice: Voice?, mobileToo: Boolean) {
        if (isLocked) return
        page.update { it.copy(sheet = null) }
        downloads.forEach { fetch(it, voice, mobileToo) }
    }

    override fun show(sheet: Sheet?) = page.update { it.copy(sheet = sheet) }

    override fun closeNotice() {
        val notice = page.value.notice
        if (notice is Notice.Downloading) {
            dismissed += notice.download
            downloads.cancel(notice.download)
        }
        page.update { it.copy(notice = downloading()) }
    }

    override fun acceptNotice() {
        if (isLocked) return
        when (val notice = page.value.notice) {
            Notice.LastTextInRecent -> {
                page.update { it.copy(notice = downloading()) }
                previous?.let(::open)
            }
            is Notice.DownloadReady -> {
                page.update { it.copy(notice = downloading()) }
                choose(notice.voice)
            }
            is Notice.Downloading -> if (downloads.states.value[notice.download] is DownloadState.Stopped) {
                downloads.start(notice.download, mobile[notice.download] ?: false)
            }
            Notice.GpuStopped -> closeNotice()
            null -> Unit
        }
    }

    override fun store() {
        val from = pages
        val at = player.state.value.sentence
        // Not leave(): the voice goes on while the app is in the background.
        enqueue { if (save()) savePlace(from, at) else tellFull() }
    }

    private fun enqueue(job: suspend () -> Unit) {
        queue.trySend(job)
    }

    private fun chosenVoice() = findVoice(preferences.choices.value.voice, shelf.voices.value)

    private suspend fun start() {
        player.setOptions(preferences.choices.value.options)
        val recent = library.recent.first()
        val open = recent.find { it.id == preferences.choices.value.openItem }
        if (open != null) {
            load(open.id)
        } else if (recent.isEmpty()) {
            load(library.addText(sampleText))
        }
    }

    private suspend fun load(id: Long) {
        val item = library.find(id) ?: return
        val chapters = if (item.isBook) library.chapters(id) else emptyList()
        val text = library.text(id, if (item.isBook) item.chapter else 0)
        val choices = preferences.choices.value
        val ownVoice = item.voice.takeIf { item.isBook }
        // A voice that is gone shows as the default, and stays stored as it is.
        val voice = findVoice(ownVoice ?: choices.voice, shelf.voices.value)
        val speed = item.speed.takeIf { item.isBook } ?: choices.speed
        pages++
        itemId = id
        isBook = item.isBook
        draft = text
        stored = text
        playerText = text
        edited = false
        preferences.change { it.copy(openItem = id) }
        player.open(text, voice, speed, if (item.isBook) item.sentence else 0)
        page.update {
            it.copy(
                item = item, text = text, isEditing = !item.isBook, chapters = chapters, voice = voice, speed = speed,
                isEnglish = isEnglish(text), tellsSpeed = false,
            ).withoutLastText()
        }
    }

    /** Puts the typed text into the library. False if it could not be stored. */
    private suspend fun save(): Boolean = try {
        write()
        true
    } catch (e: IOException) {
        false
    } catch (e: SQLiteException) {
        false
    }

    private suspend fun write() {
        if (isBook) return
        val text = draft
        if (text.isBlank()) {
            itemId = null
            preferences.change { it.copy(openItem = null) }
            page.update { it.copy(item = null) }
            return
        }
        var id = itemId
        if (id == null) {
            id = library.addText(text)
            itemId = id
            preferences.change { it.copy(openItem = id) }
        } else if (text != stored) {
            library.setText(id, text)
        } else {
            return
        }
        stored = text
        val item = library.find(id)
        page.update { it.copy(item = item) }
    }

    /** [save], and the player gets the text. */
    private suspend fun flush(sentence: Int = 0) {
        val isKept = save()
        val text = draft
        if (text != playerText) {
            playerText = text
            player.open(text, page.value.voice, page.value.speed, sentence)
            page.update { it.copy(isEnglish = isEnglish(text)) }
        }
        // After open(), which forgets why it paused.
        if (!isKept) tellFull()
    }

    /** [from] and [sentence] are from when the job was queued: by now another book or chapter may be open. */
    private suspend fun savePlace(from: Int, sentence: Int) {
        val id = itemId
        if (from != pages || id == null || !isBook) return
        try {
            if (library.find(id)?.sentence != sentence) library.update(id) { it.copy(sentence = sentence) }
        } catch (e: SQLiteException) {
            // A place that is lost must not keep the person on this book.
            tellFull()
        }
    }

    private fun queuePlace() {
        val from = pages
        val at = player.state.value.sentence
        enqueue { savePlace(from, at) }
    }

    /** Before another page. False, and told, if this one has to stay because its text could not be stored. */
    private suspend fun leave(from: Int, sentence: Int): Boolean {
        val isKept = save()
        if (isKept) savePlace(from, sentence) else player.pause(Cause.FULL)
        return isKept
    }

    /** The words come with a pause, so nothing is said while the voice is heard. */
    private fun tellFull() {
        if (!player.state.value.phase.isRunning) player.pause(Cause.FULL)
    }

    private fun play() {
        player.play()
        page.update { it.copy(isEditing = false, tellsSpeed = false).withoutLastText() }
    }

    private fun PageState.withoutLastText() =
        if (notice == Notice.LastTextInRecent) copy(notice = downloading()) else this

    /** What came from a file. While a file is being saved it only goes to Recent. */
    private suspend fun keep(id: Long) {
        if (!isLocked) load(id)
    }

    private fun tell(sheet: Sheet) {
        if (!isLocked) page.update { it.copy(sheet = sheet) }
    }

    private fun placeChanged() {
        isPlaceDue = true
        if (placing?.isActive == true) return
        placing = scope.launch {
            while (isPlaceDue) {
                isPlaceDue = false
                queuePlace()
                delay(PLACE_MILLIS)
            }
        }
    }

    private suspend fun finished(ended: PlayerState) {
        if (!save()) {
            page.update { it.copy(isEditing = true) }
            tellFull()
            return
        }
        val id = itemId ?: return
        val item = library.find(id) ?: return
        if (item.isBook) nextChapter(item) else textFinished(item, ended)
    }

    private suspend fun nextChapter(item: Item) {
        if (item.chapter + 1 >= page.value.chapters.size) return
        val stops = sleep.stopsAtChapterEnd()
        library.update(item.id) { it.copy(chapter = item.chapter + 1, sentence = 0) }
        load(item.id)
        if (!stops) play()
    }

    private suspend fun textFinished(item: Item, ended: PlayerState) {
        val tells = ended.madeIn != null && !item.toldSpeed
        val seconds = ended.total.inWholeSeconds.toInt()
        library.update(item.id) {
            it.copy(seconds = if (seconds > 0) seconds else it.seconds, toldSpeed = it.toldSpeed || tells)
        }
        val now = library.find(item.id)
        page.update { it.copy(item = now, isEditing = true, tellsSpeed = tells) }
    }

    private fun watchPlayer() {
        var last = player.state.value
        scope.launch {
            player.state.collect { now ->
                val changed = now.phase != last.phase
                val moved = now.sentence != last.sentence
                last = now
                if (changed && now.phase == Phase.FINISHED) {
                    val from = pages
                    enqueue { if (from == pages) finished(now) }
                }
                if (changed && now.phase == Phase.PAUSED) queuePlace()
                if (moved && isBook) placeChanged()
            }
        }
        scope.launch {
            player.gpuStopped.collect {
                if (toldGpu) return@collect
                toldGpu = true
                page.update { it.copy(notice = Notice.GpuStopped) }
            }
        }
        scope.launch { player.faults.collect { fault(it) } }
    }

    private suspend fun fault(kind: EngineFault.Kind) {
        val model = page.value.voice.model
        val download = model.download ?: return
        when (kind) {
            EngineFault.Kind.DAMAGED -> {
                downloads.delete(download)
                page.update { it.copy(sheet = Sheet.Damaged(model, isMissing = false)) }
            }
            EngineFault.Kind.MISSING -> page.update { it.copy(sheet = Sheet.Damaged(model, isMissing = true)) }
            EngineFault.Kind.UNSUPPORTED -> choose(DEFAULT_VOICE)
            EngineFault.Kind.REPLACED, EngineFault.Kind.OTHER -> Unit
        }
    }

    private fun fetch(download: Download, voice: Voice?, mobileToo: Boolean) {
        if (voice != null) offered[download] = voice
        mobile[download] = mobileToo
        dismissed -= download
        downloads.start(download, mobileToo)
    }

    private fun watchDownloads() {
        var before = downloads.states.value
        // One that was already under way when the app started.
        page.update { it.copy(notice = downloading()) }
        scope.launch {
            downloads.states.collect { states ->
                var ready: Download? = null
                var started = false
                for ((download, now) in states) {
                    val old = before[download]
                    if (!now.isActive) dismissed -= download
                    if (now.isActive && old?.isActive != true) started = true
                    if (now is DownloadState.Ready && old !is DownloadState.Ready && download != Download.VOICE_MAKER) {
                        ready = download
                    }
                    // Only a new try makes a new value, so each is told once.
                    if (now is DownloadState.NoSpace && now != old) {
                        page.update { it.copy(sheet = Sheet.NoSpace(download, now.needed, now.free)) }
                    }
                }
                before = states
                val done = ready
                page.update {
                    when {
                        done != null -> it.copy(notice = Notice.DownloadReady(offeredVoice(done)))
                        started || it.notice == null || it.notice is Notice.Downloading -> it.copy(notice = downloading())
                        else -> it
                    }
                }
            }
        }
    }

    private fun offeredVoice(download: Download) =
        offered[download] ?: builtInVoices(Model.entries.first { it.download == download }).first()

    private fun downloading(): Notice? {
        val active = downloads.states.value.filter { it.value.isActive && it.key !in dismissed }
        val download = active.entries.find { it.value is DownloadState.Running }?.key ?: active.keys.firstOrNull()
        return download?.let { Notice.Downloading(it) }
    }

    /** A voice of the shelf can be deleted while it is on the page. */
    private fun watchShelf() {
        scope.launch {
            shelf.voices.collect { voices ->
                val shown = page.value.voice
                val found = findVoice(shown.key, voices)
                if (found != shown) {
                    page.update { it.copy(voice = found) }
                    player.setVoice(found)
                }
            }
        }
    }

    private fun isEnglish(text: String) = looksEnglish(text.take(2_000))
}

private val DownloadState.isActive
    get() = this is DownloadState.WaitingForWifi || this is DownloadState.Waiting ||
        this is DownloadState.Running || this is DownloadState.Stopped

/** Whether one change left less than a tenth of the old characters: then it is another text. */
private fun replaces(old: String, new: String): Boolean {
    val start = old.commonPrefixWith(new).length
    val end = old.commonSuffixWith(new).length.coerceAtMost(minOf(old.length, new.length) - start)
    return (start + end) * 10 < old.length
}
