package io.github.whyisitworking.bokbok.app.play

import io.github.whyisitworking.bokbok.app.text.CHARACTERS_PER_SECOND
import io.github.whyisitworking.bokbok.app.text.splitSentences
import io.github.whyisitworking.bokbok.app.voice.EngineFault
import io.github.whyisitworking.bokbok.app.voice.EngineOptions
import io.github.whyisitworking.bokbok.app.voice.Engines
import io.github.whyisitworking.bokbok.app.voice.Piece
import io.github.whyisitworking.bokbok.app.voice.SAMPLE_RATE
import io.github.whyisitworking.bokbok.app.voice.SpeechEngine
import io.github.whyisitworking.bokbok.app.voice.Voice
import java.io.File
import java.io.IOException
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.takeWhile
import kotlinx.coroutines.launch
import kotlinx.coroutines.plus
import kotlinx.coroutines.withContext

private const val AHEAD = 45L * SAMPLE_RATE
private const val BLOCK = 1_200
private const val PUBLISH_MILLIS = 30L
private const val FADE_STEPS = 50
private const val FADE_STEP_MILLIS = 100L

/**
 * @param dispatcher Has one thread: everything of the player runs on it.
 * @param folder For the finished sound. Everything in it is deleted at the start.
 * @param onPiece Called after each piece, with the engine that made it.
 */
class StoredSpeechPlayer(
    scope: CoroutineScope,
    private val dispatcher: CoroutineDispatcher,
    private val engines: Engines,
    private val output: SoundOutput,
    private val rights: SoundRights,
    private val folder: File,
    private val onPiece: (SpeechEngine) -> Unit = {},
) : SpeechPlayer {
    /** A place in the sound: a sentence, and samples from its beginning. */
    private data class Place(val sentence: Int, val offset: Int)

    /** What was given to the output by one write: [before] is [written] before it. */
    private class Chunk(val before: Long, val place: Place, val count: Int)

    /** A stream that is being made. [next] is the sentence that it will give next. */
    private class Run(var next: Int) {
        lateinit var job: Job
    }

    private val scope = scope + dispatcher

    private val stateFlow = MutableStateFlow(PlayerState())
    override val state = stateFlow.asStateFlow()
    private val sentencesFlow = MutableStateFlow<List<IntRange>>(emptyList())
    override val sentences = sentencesFlow.asStateFlow()
    private val faultsFlow = MutableSharedFlow<EngineFault.Kind>(extraBufferCapacity = 8)
    override val faults = faultsFlow.asSharedFlow()
    private val gpuStoppedFlow = MutableSharedFlow<Unit>(extraBufferCapacity = 8)
    override val gpuStopped = gpuStoppedFlow.asSharedFlow()

    private var text = ""
    private var spans: List<IntRange> = emptyList()
    private var voice: Voice? = null
    private var askedSpeed = 1f
    private var options = EngineOptions()
    private var store: SoundStore? = null
    private var stores = 0
    private var lengths = Lengths(emptyList(), CHARACTERS_PER_SECOND.toDouble())

    /** What goes to the output next. */
    private var cursor = Place(0, 0)
    private var wantsPlay = false
    private var hasStarted = false
    private var hasFinished = false
    private var cause: Cause? = null
    private var isLocked = false

    /** Samples given to the output since the last flush. */
    private var written = 0L
    private val chunks = ArrayDeque<Chunk>()
    private var lastHeard = 0L
    /** [lastHeard] as it was when the state was last published. */
    private var shownHeard = 0L
    /** Rises with each jump, so that what was under way before one is not taken for what comes after. */
    private var jumps = 0
    private var writing: Job? = null
    private var fading: Job? = null

    private var run: Run? = null
    private var computing = Duration.ZERO
    private var isMaking = false
    private var makeFault: Exception? = null

    /** The bar and the time never go back until a jump or a change. */
    private var leastPlayed = 0.0
    private var leastFraction = 0f

    /** Rises when something changed that a waiting coroutine may care about. */
    private val changes = MutableStateFlow(0L)

    private val speed get() = if (voice?.model?.hasSpeed == false) 1f else askedSpeed

    init {
        rights.onLost = { pause(it) }
        this.scope.launch {
            folder.listFiles()?.forEach { it.deleteRecursively() }
            folder.mkdirs()
        }
        this.scope.launch { feed() }
        this.scope.launch { tick() }
    }

    override fun open(text: String, voice: Voice, speed: Float, sentence: Int) = command {
        stopSound()
        store?.close()
        this.text = text
        this.voice = voice
        askedSpeed = speed
        spans = splitSentences(text)
        sentencesFlow.value = spans
        hasStarted = false
        cause = null
        newSound(CHARACTERS_PER_SECOND.toDouble() * this.speed)
        cursor = Place(sentence.coerceIn(0, spans.lastIndex.coerceAtLeast(0)), 0)
        lengths.hold(before = cursor.sentence)
    }

    override fun play() = command {
        if (spans.isEmpty()) return@command
        if (!rights.take()) {
            cause = rights.refusal
            return@command
        }
        if (store == null) store = newStore()
        if (store == null) return@command pauseNow(Cause.FULL)
        if (hasFinished) jump(Place(0, 0))
        endFade()
        wantsPlay = true
        hasStarted = true
        cause = null
        if (!speaker { output.play() }) return@command pauseNow(Cause.FAILED)
        steer()
    }

    override fun pause(cause: Cause?) = command { pauseNow(cause) }

    override fun jumpTo(sentence: Int) = command {
        if (spans.isNotEmpty()) jump(Place(sentence.coerceIn(0, spans.lastIndex), 0))
    }

    override fun jumpBy(seconds: Int) = command {
        if (spans.isEmpty()) return@command
        // Right after a jump nothing is heard yet, so this is where that jump went.
        val from = position()
        // A jump by time would start a last sentence that is still being made again.
        if (seconds > 0 && from.sentence == spans.lastIndex && !isComplete(from.sentence)) {
            return@command jump(Place(from.sentence, size(from.sentence)))
        }
        val time = lengths.before(from.sentence) + from.offset.toDouble() / SAMPLE_RATE
        jumpToTime(time + seconds, forwardFrom = if (seconds > 0) from.sentence else null)
    }

    override fun jumpToFraction(fraction: Float) = command {
        if (spans.isNotEmpty()) jumpToTime(fraction * lengths.total, forwardFrom = null)
    }

    override fun setVoice(voice: Voice) = command {
        if (voice != this.voice) change { this.voice = voice }
    }

    override fun setSpeed(speed: Float) = command {
        val before = this.speed
        askedSpeed = speed
        if (this.speed != before) change {}
    }

    override fun setOptions(options: EngineOptions) = command {
        if (options != this.options) change { this.options = options }
    }

    override fun fadeOut() = command {
        if (!wantsPlay) return@command
        endFade()
        fading = scope.launch {
            for (step in 1..FADE_STEPS) {
                delay(FADE_STEP_MILLIS)
                speaker { output.setVolume(1f - step.toFloat() / FADE_STEPS) }
            }
            fading = null
            pauseNow(null)
            speaker { output.setVolume(1f) }
            publish()
            wake()
        }
    }

    override suspend fun makeAll(onProgress: (made: Duration, total: Duration) -> Unit): MadeSound =
        withContext(dispatcher) {
            pauseNow(null)
            isLocked = true
            isMaking = true
            makeFault = null
            publish()
            // A run that is far enough ahead for playing has to go on now.
            wake()
            try {
                val store = store ?: newStore().also { store = it } ?: throw IOException("No room for the sound")
                while (true) {
                    makeFault?.let { throw it }
                    val seen = changes.value
                    onProgress(lengths.made.seconds, lengths.total.seconds)
                    if (store.firstMissing(0) == null) break
                    steer()
                    changes.first { it != seen }
                }
                store
            } finally {
                isMaking = false
                dropRun()
                publish()
                wake()
            }
        }

    override fun unlock() {
        scope.launch {
            isLocked = false
            // Saving has made sentences before the place: the time there is better known now, also if it is less.
            leastPlayed = 0.0
            leastFraction = 0f
            publish()
            wake()
        }
    }

    private fun command(body: () -> Unit) {
        scope.launch {
            if (isLocked) return@launch
            body()
            publish()
            wake()
        }
    }

    private fun wake() {
        changes.value++
    }

    private fun pauseNow(cause: Cause?) {
        if (isLocked) return
        speaker { output.pause() }
        rights.giveBack()
        wantsPlay = false
        this.cause = cause
        endFade()
    }

    private fun endFade() {
        val fade = fading ?: return
        fading = null
        fade.cancel()
        speaker { output.setVolume(1f) }
    }

    /** Android may fail to open the loudspeaker again after it died; that must not end the app. */
    private inline fun speaker(call: () -> Unit): Boolean = try {
        call()
        true
    } catch (e: RuntimeException) {
        false
    }

    private fun heard(): Long {
        speaker { lastHeard = output.heard }
        return lastHeard
    }

    /** Throws away what is on its way to the output. */
    private fun flush() {
        writing?.cancel()
        jumps++
        val flushed = speaker { output.flush() }
        chunks.clear()
        written = 0
        lastHeard = 0
        hasFinished = false
        leastPlayed = 0.0
        leastFraction = 0f
        if (!flushed) pauseNow(Cause.FAILED)
    }

    private fun jump(to: Place) {
        endFade()
        flush()
        cursor = to
        lengths.hold(before = to.sentence)
        steer()
        wake()
    }

    private fun jumpToTime(seconds: Double, forwardFrom: Int?) {
        val last = spans.lastIndex
        if (seconds >= lengths.total) {
            jump(Place(last, if (isComplete(last)) size(last) else 0))
            return
        }
        var (sentence, into) = lengths.at(seconds.coerceAtLeast(0.0))
        if (isComplete(sentence)) {
            jump(Place(sentence, (into * SAMPLE_RATE).toInt().coerceIn(0, size(sentence))))
            return
        }
        // Forward must not go back to the start of the sentence that is heard.
        if (forwardFrom != null && sentence <= forwardFrom) sentence = (forwardFrom + 1).coerceAtMost(last)
        jump(Place(sentence, 0))
    }

    /** No sound, no run, and nothing under way. */
    private fun stopSound() {
        dropRun()
        endFade()
        speaker { output.pause() }
        flush()
        rights.giveBack()
        wantsPlay = false
    }

    /** An empty store for the text as it is to be spoken now. */
    private fun newSound(rate: Double) {
        lengths = Lengths(spans, rate)
        computing = Duration.ZERO
        store = newStore()
    }

    private fun newStore(): SoundStore? = try {
        folder.mkdirs() // it may have been removed while the app lives
        SoundStore(File(folder, "sound-${++stores}"), spans.size)
    } catch (e: IOException) {
        cause = Cause.FULL
        null
    }

    /** The voice or the like changes: the sound is made again, from the start of the sentence that is heard. */
    private fun change(edit: () -> Unit) {
        if (spans.isEmpty()) return edit()
        val sentence = if (hasFinished) 0 else position().sentence
        dropRun()
        store?.close()
        val old = lengths
        val oldSpeed = speed.toDouble()
        edit()
        // The rate and the time up to here are taken over, so that the place on the bar hardly moves.
        newSound(old.rate / oldSpeed * speed)
        lengths.carry(old, sentence, oldSpeed / speed)
        jump(Place(sentence, 0))
        if (store == null) pauseNow(Cause.FULL)
    }

    private fun isComplete(sentence: Int) = store?.isComplete(sentence) == true

    private fun size(sentence: Int) = store?.size(sentence) ?: 0

    private fun note(sentence: Int) {
        if (sentence < spans.size) lengths.set(sentence, size(sentence), isComplete(sentence))
    }

    /** Decides what is made. */
    private fun steer() {
        val store = store ?: return
        val need = store.firstMissing(if (isMaking) 0 else cursor.sentence.coerceAtMost(spans.size))
        if (run != null && run?.next != need) dropRun()
        if (need == null || !(wantsPlay || isMaking) || run != null) return
        if (isMaking || !isFarAhead()) startRun(need, store)
    }

    /** Whether 45 seconds are ready behind the cursor. */
    private fun isFarAhead(): Boolean {
        var samples = -cursor.offset.toLong()
        var sentence = cursor.sentence
        while (sentence < spans.size && samples < AHEAD) {
            samples += size(sentence)
            if (!isComplete(sentence)) break
            sentence++
        }
        return samples >= AHEAD
    }

    private fun dropRun() {
        val dropped = run ?: return
        run = null
        dropped.job.cancel()
        store?.dropIncomplete()
        note(dropped.next)
    }

    private fun startRun(first: Int, store: SoundStore) {
        val voice = voice ?: return
        val mine = Run(first)
        run = mine
        mine.job = scope.launch {
            try {
                val engine = engines.get(voice, options)
                val cutter = PieceCutter(text, spans, first)
                var usedGpu = engine.usesGpu
                var isCut = false
                var asked = TimeSource.Monotonic.markNow()
                engine.stream(text.substring(spans[first].first), voice, speed).takeWhile { piece ->
                    if (run !== mine) return@takeWhile false
                    computing += asked.elapsedNow()
                    keep(mine, store, cutter.cut(piece))
                    onPiece(engine)
                    if (usedGpu && !engine.usesGpu) gpuStoppedFlow.tryEmit(Unit)
                    usedGpu = engine.usesGpu
                    val goesOn = goOn(mine, store)
                    isCut = !goesOn
                    asked = TimeSource.Monotonic.markNow()
                    goesOn
                }.collect()
                if (run === mine && !isCut) {
                    keep(mine, store, cutter.end())
                    run = null
                    wake()
                    steer()
                }
            } catch (e: EngineFault) {
                failed(mine, e)
            } catch (e: IOException) {
                failed(mine, e)
            }
        }
    }

    private fun keep(mine: Run, store: SoundStore, parts: List<Part>) {
        for (part in parts) {
            store.add(part)
            note(part.sentence)
            mine.next = if (part.isComplete) part.sentence + 1 else part.sentence
        }
        wake()
    }

    /** Waits until more is needed; not asking keeps the engine from computing it. False if the run is over. */
    private suspend fun goOn(mine: Run, store: SoundStore): Boolean {
        if (mine.next >= spans.size || store.isComplete(mine.next)) {
            run = null
            steer()
            return false
        }
        steer()
        while (run === mine) {
            val seen = changes.value
            if (isMaking || !isFarAhead()) return true
            changes.first { it != seen }
        }
        return false
    }

    private fun failed(mine: Run, fault: Exception) {
        if (run !== mine) return
        dropRun()
        val kind = (fault as? EngineFault)?.kind
        when {
            kind == EngineFault.Kind.REPLACED -> steer()
            isMaking -> makeFault = fault
            kind == null -> pauseNow(Cause.FULL)
            kind == EngineFault.Kind.OTHER -> pauseNow(Cause.FAILED)
            else -> {
                pauseNow(null)
                faultsFlow.tryEmit(kind)
            }
        }
        publish()
        wake()
    }

    /** Gives the sound at the cursor to the output, as long as the person wants to hear it. */
    private suspend fun feed() {
        val sound = ShortArray(BLOCK)
        val silence = ShortArray(BLOCK)
        while (true) {
            val seen = changes.value
            val store = store
            if (!wantsPlay || store == null) {
                changes.first { it != seen }
                continue
            }
            steer()
            val at = cursor
            if (at.sentence >= spans.size) {
                // Android may not play a buffer that is not full, so silence follows until all the speech was heard.
                val end = chunks.lastOrNull()?.let { it.before + it.count } ?: 0L
                if (heard() < end) send(silence, BLOCK) else finish(store)
                continue
            }
            val count = try {
                store.read(at.sentence, at.offset, sound)
            } catch (e: IOException) {
                pauseNow(Cause.FULL)
                publish()
                continue
            }
            if (count > 0) {
                chunks.addLast(Chunk(written, at, count))
                // Only what is older than the chunk that is heard can be forgotten.
                position()
                if (send(sound, count)) cursor = Place(at.sentence, at.offset + count)
                wake()
            } else if (store.isComplete(at.sentence)) {
                cursor = Place(at.sentence + 1, 0)
                wake()
            } else {
                changes.first { it != seen }
            }
        }
    }

    /** False if a jump or a fault came in between: then nothing may be moved. */
    private suspend fun send(samples: ShortArray, count: Int): Boolean {
        val jump = jumps
        var isBroken = false
        // A child of its own, so that a jump can take back a write that waits for room.
        val job = scope.launch(start = CoroutineStart.UNDISPATCHED) {
            try {
                output.write(samples, count)
            } catch (e: CancellationException) {
                throw e
            } catch (e: RuntimeException) {
                isBroken = true
            }
        }
        writing = job
        job.join()
        if (jump != jumps) return false
        if (isBroken) {
            pauseNow(Cause.FAILED)
            publish()
            return false
        }
        written += count
        return true
    }

    private fun finish(store: SoundStore) {
        speaker { output.pause() }
        rights.giveBack()
        endFade()
        wantsPlay = false
        if (store.firstMissing(0) == null && spans.indices.all { store.size(it) == 0 }) {
            // There was nothing to say.
            hasStarted = false
            cursor = Place(0, 0)
            chunks.clear()
        } else {
            hasFinished = true
        }
        publish()
        wake()
    }

    /** Where the voice is. Not the cursor, which is up to half a second ahead. */
    private fun position(): Place {
        val heard = heard()
        while (chunks.size > 1 && chunks[1].before <= heard) chunks.removeFirst()
        val chunk = chunks.firstOrNull()
        var (sentence, offset) = if (chunk == null) {
            cursor
        } else {
            Place(chunk.place.sentence, chunk.place.offset + (heard - chunk.before).coerceIn(0, chunk.count.toLong()).toInt())
        }
        // A sentence that was heard to its end is done: the next one will be.
        while (sentence < spans.lastIndex && isComplete(sentence) && offset >= size(sentence)) {
            sentence++
            offset = 0
        }
        if (sentence > spans.lastIndex && spans.isNotEmpty()) return Place(spans.lastIndex, size(spans.lastIndex))
        return Place(sentence, offset)
    }

    private suspend fun tick() {
        while (true) {
            val seen = changes.value
            if (wantsPlay) {
                delay(PUBLISH_MILLIS)
                publish()
            } else {
                changes.first { it != seen }
            }
        }
    }

    private fun publish() {
        if (spans.isEmpty()) {
            stateFlow.value = PlayerState(cause = cause, isLocked = isLocked)
            return
        }
        val at = position()
        val heard = heard()
        // A track can leave its very last samples unplayed until more arrive: near the end, standing still is enough.
        val isOut = heard >= written || heard == shownHeard && heard >= written - SAMPLE_RATE / 10
        shownHeard = heard
        val isStarved = cursor.sentence < spans.size && !isComplete(cursor.sentence) &&
            cursor.offset >= size(cursor.sentence) && isOut
        val phase = when {
            hasFinished -> Phase.FINISHED
            wantsPlay -> if (isStarved) Phase.GETTING_READY else Phase.PLAYING
            hasStarted -> Phase.PAUSED
            else -> Phase.READY
        }
        val word = if (hasStarted && !hasFinished) {
            store?.words(at.sentence)?.lastOrNull { it.start <= at.offset }?.source
        } else {
            null
        }
        val played = if (hasFinished) {
            lengths.total
        } else {
            maxOf(leastPlayed, lengths.before(at.sentence) + at.offset.toDouble() / SAMPLE_RATE)
        }
        leastPlayed = played
        val total = maxOf(lengths.total, played)
        leastFraction = when {
            hasFinished -> 1f
            total > 0 -> maxOf(leastFraction, (played / total).toFloat())
            else -> leastFraction
        }
        val madeIn = store?.takeIf { hasFinished && it.firstMissing(0) == null }?.let { store ->
            val samples = spans.indices.sumOf { store.size(it).toLong() }
            MadeIn((samples.toDouble() / SAMPLE_RATE).seconds, computing)
        }
        stateFlow.value = PlayerState(
            phase = phase,
            sentence = at.sentence,
            word = word,
            spokenUntil = if (hasFinished) text.length else word?.first ?: spans[at.sentence].first,
            played = played.seconds,
            total = total.seconds,
            fraction = leastFraction,
            cause = cause,
            madeIn = madeIn,
            isLocked = isLocked,
        )
    }
}
