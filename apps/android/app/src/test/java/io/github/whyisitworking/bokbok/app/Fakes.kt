package io.github.whyisitworking.bokbok.app

import io.github.whyisitworking.bokbok.app.books.BookChapter
import io.github.whyisitworking.bokbok.app.data.ChapterInfo
import io.github.whyisitworking.bokbok.app.data.Choices
import io.github.whyisitworking.bokbok.app.data.Item
import io.github.whyisitworking.bokbok.app.data.Library
import io.github.whyisitworking.bokbok.app.data.Preferences
import io.github.whyisitworking.bokbok.app.play.Cause
import io.github.whyisitworking.bokbok.app.play.MadeSound
import io.github.whyisitworking.bokbok.app.play.Phase
import io.github.whyisitworking.bokbok.app.play.PlayerState
import io.github.whyisitworking.bokbok.app.play.SoundOutput
import io.github.whyisitworking.bokbok.app.play.SoundRights
import io.github.whyisitworking.bokbok.app.play.SpeechPlayer
import io.github.whyisitworking.bokbok.app.voice.EngineFault
import io.github.whyisitworking.bokbok.app.voice.EngineOptions
import io.github.whyisitworking.bokbok.app.voice.Engines
import io.github.whyisitworking.bokbok.app.voice.Piece
import io.github.whyisitworking.bokbok.app.voice.SpeechEngine
import io.github.whyisitworking.bokbok.app.voice.Voice
import io.github.whyisitworking.bokbok.app.voice.Word
import kotlin.time.Duration
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.map

/** Speaks every character for 10 ms: 240 samples with its place in [whole] as their value, or 0 for a space. */
class FakeEngines(var whole: String) : Engines {
    /** What was asked for: text, voice and speed. */
    val requests = mutableListOf<Triple<String, Voice, Float>>()
    var sentencesPerPiece = 1
    var millisPerPiece = 0L
    /** How many were made in all. */
    var pieces = 0
    var fault: EngineFault? = null
    var gpu = true
    /** How long a character takes. */
    var samplesPerCharacter = 240

    override suspend fun get(voice: Voice, options: EngineOptions) = object : SpeechEngine {
        override val usesGpu get() = gpu
        override val gpuRefused = false
        override fun stream(text: String, voice: Voice, speed: Float) = flow {
            requests += Triple(text, voice, speed)
            fault?.let { throw it }
            val offset = whole.length - text.length // the player always speaks to the end of the text
            var at = 0
            for (part in Regex("[^.]+\\.?\\s*").findAll(text).map { it.value }.chunked(sentencesPerPiece)) {
                val piece = part.joinToString("")
                if (millisPerPiece > 0) delay(millisPerPiece)
                pieces++
                if (piece.any(Char::isLetterOrDigit)) {
                    val samples = FloatArray(piece.length * samplesPerCharacter) { i ->
                        if (piece[i / samplesPerCharacter].isWhitespace()) 0f else (offset + at + i / samplesPerCharacter) / 32767f
                    }
                    val from = at
                    emit(Piece(samples, Regex("\\S+").findAll(piece).filter { it.value.any(Char::isLetterOrDigit) }.map {
                        Word(from + it.range.first..from + it.range.last,
                            (from + it.range.first) * samplesPerCharacter.toLong(), (from + it.range.last + 1) * samplesPerCharacter.toLong())
                    }.toList()))
                }
                at += piece.length
            }
        }
    }

    override suspend fun close() = Unit
}

/** Plays in virtual time. [now] is `testScheduler::currentTime`. Holds half a second. */
class FakeOutput(private val now: () -> Long) : SoundOutput {
    /** Since the last flush. */
    val written = mutableListOf<Short>()
    var flushes = 0
    var volume = 1f
        private set
    private var before = 0L
    private var since: Long? = null

    override val heard get() = minOf(written.size.toLong(), before + (since?.let { (now() - it) * 24 } ?: 0))
    private fun settle() { before = heard; if (since != null) since = now() }
    override suspend fun write(samples: ShortArray, count: Int) {
        while (written.size - heard >= 12_000) delay(10)
        settle() // silence that passed meanwhile does not count
        for (i in 0 until count) written += samples[i]
    }
    override fun play() { if (since == null) since = now() }
    override fun pause() { before = heard; since = null }
    override fun flush() { written.clear(); before = 0; if (since != null) since = now(); flushes++ }
    override fun setVolume(volume: Float) { this.volume = volume }

    /** The place in the text of the first thing that can be heard since the last flush. */
    val firstPlace get() = written.first { it != 0.toShort() }.toInt()
}

class FakeRights : SoundRights {
    override var onLost: (Cause) -> Unit = {}
    override var refusal = Cause.CALL
    var isGranted = true
    var isHeld = false
    override fun take(): Boolean { isHeld = isGranted; return isGranted }
    override fun giveBack() { isHeld = false }
}

/** Remembers what it was told in [calls], such as "jumpTo 3". The test changes [state] itself. */
class FakePlayer : SpeechPlayer {
    val calls = mutableListOf<String>()
    override val state = MutableStateFlow(PlayerState())
    override val sentences = MutableStateFlow<List<IntRange>>(emptyList())
    override val faults = MutableSharedFlow<EngineFault.Kind>(extraBufferCapacity = 8)
    override val gpuStopped = MutableSharedFlow<Unit>(extraBufferCapacity = 8)
    var made: MadeSound? = null
    var makeFault: Exception? = null

    override fun open(text: String, voice: Voice, speed: Float, sentence: Int) {
        calls += "open '$text' ${voice.key} $speed $sentence"
        state.value = PlayerState(if (text.isBlank()) Phase.EMPTY else Phase.READY, sentence)
    }
    override fun play() { calls += "play"; state.value = state.value.copy(phase = Phase.PLAYING) }
    override fun pause(cause: Cause?) { calls += "pause $cause"; state.value = state.value.copy(phase = Phase.PAUSED, cause = cause) }
    override fun jumpTo(sentence: Int) { calls += "jumpTo $sentence" }
    override fun jumpBy(seconds: Int) { calls += "jumpBy $seconds" }
    override fun jumpToFraction(fraction: Float) { calls += "jumpToFraction $fraction" }
    override fun setVoice(voice: Voice) { calls += "setVoice ${voice.key}" }
    override fun setSpeed(speed: Float) { calls += "setSpeed $speed" }
    override fun setOptions(options: EngineOptions) { calls += "setOptions" }
    override fun fadeOut() { calls += "fadeOut" }
    override suspend fun makeAll(onProgress: (Duration, Duration) -> Unit): MadeSound {
        calls += "makeAll"
        makeFault?.let { throw it }
        return made!!
    }
    override fun unlock() { calls += "unlock" }
}

class FakePreferences(first: Choices = Choices()) : Preferences {
    override val choices = MutableStateFlow(first)
    override fun change(edit: (Choices) -> Choices) { choices.value = edit(choices.value) }
}

class FakeLibrary : Library {
    val items = MutableStateFlow<Map<Long, Item>>(emptyMap())
    val texts = mutableMapOf<Pair<Long, Int>, String>()
    private val books = mutableMapOf<Long, List<BookChapter>>()
    private val removed = mutableSetOf<Long>()
    private var last = 0L
    override val recent get() = items.map { all -> all.values.filter { it.id !in removed }.sortedByDescending { it.usedAt } }
    override suspend fun find(id: Long) = items.value[id]
    override suspend fun addText(text: String): Long {
        val id = ++last
        texts[id to 0] = text
        items.value += id to Item(id, false, text.take(80), id)
        return id
    }
    override suspend fun setText(id: Long, text: String) { texts[id to 0] = text }
    override suspend fun addBook(title: String, chapters: List<BookChapter>): Long {
        val id = ++last
        books[id] = chapters
        chapters.forEachIndexed { i, chapter -> texts[id to i] = chapter.text }
        items.value += id to Item(id, true, title, id)
        return id
    }
    override suspend fun chapters(id: Long) = books[id].orEmpty().map { ChapterInfo(it.title, it.text.length) }
    override suspend fun text(id: Long, chapter: Int) = texts.getValue(id to chapter)
    override suspend fun update(id: Long, change: (Item) -> Item) { items.value += id to change(items.value.getValue(id)) }
    override suspend fun remove(id: Long) { removed += id; items.value = items.value.toMap() }
    override suspend fun restore(id: Long) { removed -= id }
    override suspend fun forgetRemoved() { items.value -= removed }
}
