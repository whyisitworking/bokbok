package io.github.whyisitworking.kittenoxide

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTimestamp
import android.media.AudioTrack
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.Process
import kotlin.coroutines.Continuation
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.coroutines.suspendCoroutine
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.nanoseconds
import kotlin.time.Duration.Companion.seconds

/**
 * Where a speech is heard. Each speech has one of its own, so that an old one cannot disturb the sound of a new one.
 *
 * Cancelling does not end the waiting calls, only [stop] does. It has to be called at the end too.
 */
internal interface AudioOutput {
    /**
     * Is called on the output's thread when the sound cannot go on, and has to call [pause] or [stop]. Gets null if
     * [resume] may help, or else what makes the sound impossible. To be set before anything is called.
     */
    var onInterruption: (Exception?) -> Unit

    /**
     * Throws [KittenException.Interrupted] if another app keeps the sound for itself. It can then be paused and resumed.
     *
     * After a [pause] before this, it does not begin to play yet.
     */
    suspend fun start()

    /** Returns once fewer than 2 pieces are waiting, or after [stop]. */
    suspend fun enqueue(samples: FloatArray)

    /**
     * Returns once the sample [sample] of the speech begins to be heard, or after [finish] or [stop]. One call at a
     * time.
     */
    suspend fun waitUntilHeard(sample: Long)

    /** Returns once all has been heard, or after [stop]. By then the output and the audio focus are free again. */
    suspend fun finish()

    /**
     * Silent at once, and gives the output and the audio focus back. The waiting calls go on waiting, but [enqueue] has
     * room for as much as before.
     */
    fun pause()

    /**
     * Goes on where the sound stopped, or a little before. Calls [answer] once: with false if the system refuses the
     * sound now, or with what makes it impossible. True if it was not paused, or has ended.
     *
     * Before [start], it only takes the audio focus, and keeps it for that.
     */
    fun resume(answer: (Result<Boolean>) -> Unit)

    /** Silent at once. Releases every waiting call. */
    fun stop()
}

/**
 * Plays pieces one right after another, on a thread of its own. Nothing blocks that thread for long: it gives the track
 * what fits, and looks again a little later. So [stop] is served at once.
 *
 * Every pause ends the track, and [resume] makes a new one. The old one could be dead by then, or belong to headphones
 * that are gone.
 */
internal class Player(
    private val context: Context, private val managesAudioFocus: Boolean, private val volume: Float = 1f,
    private val makeHandler: (Looper) -> Handler = ::Handler,
) : AudioOutput {
    @Volatile override var onInterruption: (Exception?) -> Unit = {}

    /** Guards what follows. */
    private val lock = Any()
    private var stopped = false

    /** Null before the first work, and after [release]. */
    private var handler: Handler? = null

    /** Whether [pause] was called after the latest [resume]. */
    private var holds = false

    /** What to do instead of the work that has not begun, if it never does. */
    private val queued = mutableSetOf<() -> Unit>()

    // On the thread only.

    private var released = false
    private var started = false

    /** Then there is no track, and no audio focus. */
    private var paused = false
    private var focus: AudioFocus? = null
    private var listening = false
    private var waitingForRoom: Continuation<Unit>? = null
    private var waitingForEnd: Continuation<Unit>? = null
    private var waitingForSample: Continuation<Unit>? = null
    private var awaitedSample = 0L

    /** Not private for the tests. */
    @Volatile var track: AudioTrack? = null
        private set

    /** What [AudioTrack.setVolume] was given. */
    @Volatile var trackVolume = 1f
        private set

    /** Those that may still have to be played, also once more after a pause. The first begins at [piecesStart]. */
    private val pieces = ArrayDeque<FloatArray>()
    private var piecesStart = 0L

    /** Up to where the track has taken the samples, with the silence at the end. */
    private var given = 0L

    /** Where the pieces end that have not been played, counted in samples from the beginning. */
    private val ends = ArrayDeque<Long>()

    /** How many samples there are so far, up to where they have been played, and where this track has begun. */
    private var length = 0L
    private var played = 0L
    private var begun = 0L

    /** The track's own count of what it has played. It starts again from the other end after 49 hours. */
    private var position = 0

    /** How many times in a row the track had not moved, and how many of these it was full. */
    private var still = 0
    private var stuck = 0

    /** Whether a track has failed, and none has really played since then. */
    private var hasFailed = false

    // Of this track.
    private var ending = EndOfSound(INTERVAL)
    private var heard = HeardSound()

    /** Whether the headphones went away, with what was on its way to them. */
    private var isCutOff = false

    private val feeding = Runnable(::feed)
    private val looking = Runnable { look(isFirst = false) }

    private val unplugged = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            isCutOff = true
            interrupt()
        }
    }

    override suspend fun start() = onThread { call ->
        started = true
        try {
            if (!paused && !open()) throw KittenException.Interrupted()
        } catch (e: Exception) {
            return@onThread call.resumeWithException(e)
        }
        call.resume(Unit)
    }

    override suspend fun enqueue(samples: FloatArray) = onThread { call ->
        pieces += samples
        length += samples.size
        ends += length
        if (hasRoom()) call.resume(Unit) else waitingForRoom = call
    }

    override suspend fun waitUntilHeard(sample: Long) = onThread { call ->
        waitingForSample = call
        awaitedSample = sample
        look(isFirst = true)
    }

    override suspend fun finish() = onThread { waitingForEnd = it }

    override fun pause() {
        synchronized(lock) {
            holds = true
            handler()?.post(::halt)
        }
    }

    override fun resume(answer: (Result<Boolean>) -> Unit) {
        synchronized(lock) { holds = false }
        post(orElse = { answer(Result.success(true)) }) { answer(runCatching(::goOn)) }
    }

    override fun stop() {
        val handler = synchronized(lock) {
            stopped = true
            handler
        }
        handler?.postAtFrontOfQueue(::release)
    }

    /**
     * Under the lock. Null once this has ended. Whatever needs the thread first begins it, and gives it work before
     * anything else can.
     */
    private fun handler(): Handler? {
        if (stopped || handler != null) return handler
        val thread = HandlerThread("kitten-oxide-player", Process.THREAD_PRIORITY_AUDIO)
        thread.start()
        return makeHandler(thread.looper).also { handler = it }
    }

    /** Runs [work] on the thread. It has to resume the call or keep it; [release] resumes those that are kept. */
    private suspend fun onThread(work: (Continuation<Unit>) -> Unit) = suspendCoroutine { call ->
        post(orElse = { call.resume(Unit) }) { work(call) }
    }

    /**
     * Runs [work] on the thread, or [orElse] if that has ended. [release] does so for what is still in the queue:
     * Android 17 can accept work and never run it, if the looper quits just then.
     */
    private fun post(orElse: () -> Unit, work: () -> Unit) {
        val isQueued = synchronized(lock) {
            val isPosted = handler()?.post { if (synchronized(lock) { queued.remove(orElse) }) work() } == true
            isPosted.also { if (it) queued += orElse }
        }
        if (!isQueued) orElse()
    }

    // On the thread.

    /** Returns false if another app keeps the sound for itself. Has no effect if this has the focus already. */
    private fun takeFocus(): Boolean {
        if (!managesAudioFocus || focus != null) return true
        focus = AudioFocus.acquire(context, this) ?: return false
        // Only the system can send this one, so the receiver needs no export flag.
        context.registerReceiver(unplugged, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY), null, handler)
        listening = true
        return true
    }

    /** Begins at [played]. Returns false if another app keeps the sound for itself. */
    private fun open(): Boolean {
        if (!takeFocus()) return false
        paused = false
        isCutOff = false
        begun = played
        given = played
        position = 0
        still = 0
        stuck = 0
        ending = EndOfSound(INTERVAL)
        heard = HeardSound()
        val track = AudioTrack.Builder()
            .setAudioAttributes(SPEECH)
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setSampleRate(KittenTts.SAMPLE_RATE)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()
            )
            .setBufferSizeInBytes(KittenTts.SAMPLE_RATE / 2 * Float.SIZE_BYTES) // half a second
            .build()
        // Otherwise a track only begins when it is full. Before Android 12, a first piece of less than half a second
        // therefore waits for the second one: silence would fill the track, but would then be heard between the two.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) track.setStartThresholdInFrames(silence.size)
        this.track = track
        adjustVolume()
        track.play()
        feed()
        return true
    }

    /** Gives back all that [open] or [takeFocus] took. */
    private fun close() {
        track?.run {
            pause()
            flush()
            release()
        }
        track = null
        if (listening) context.unregisterReceiver(unplugged)
        listening = false
        focus?.release(this)
        focus = null
    }

    private fun halt() {
        if (released || paused) return
        paused = true
        handler!!.removeCallbacks(feeding)
        handler!!.removeCallbacks(looking)
        track?.let { track ->
            val timestamp = timestamp(track) // a paused track may have none
            track.pause()
            val head = track.playbackHeadPosition
            val end = playedUntil(head)
            played = placeToResume(begun, end, heard.samples(end, head, timestamp, System.nanoTime()), isCutOff)
        }
        close()
    }

    /** Returns whether it plays again, or will do so from [start] on. */
    private fun goOn(): Boolean {
        if (released || !paused) return true
        if (synchronized(lock) { holds } || !(if (started) open() else takeFocus())) return false
        paused = false
        if (waitingForSample != null) look(isFirst = true)
        return true
    }

    /** Gives the track what it can take, and does so again and again. */
    private fun feed() {
        val track = track ?: return
        val full = fill(track) ?: return fail()

        val before = position
        position = track.playbackHeadPosition
        val moved = position - before // also right when the count has started again
        if (moved > 0) played += moved
        if (played - begun >= BEGINNING) hasFailed = false
        while (ends.isNotEmpty() && ends.first() <= played) ends.removeFirst()
        // Not as soon as they are played, since a pause may go back.
        while (pieces.isNotEmpty() && piecesStart + pieces.first().size <= played - HeardSound.LONGEST_LAG) {
            piecesStart += pieces.removeFirst().size
        }
        if (waitingForEnd != null && played >= length && hasEnded(track)) return release()

        // Counts the looks and not the time: this thread may have been held up. A track that is not full may stand
        // still, because it waits for more.
        still = if (moved == 0) still + 1 else 0
        stuck = if (full && moved == 0) stuck + 1 else 0
        if (INTERVAL * stuck > if (played - begun < BEGINNING) PATIENCE_AT_FIRST else PATIENCE) return fail()
        val waitsForMore = !full && INTERVAL * still > PAUSE // even with two pieces, if they are very short
        if (hasRoom() || waitsForMore) waitingForRoom.also { waitingForRoom = null }?.resume(Unit)
        handler!!.postDelayed(feeding, INTERVAL.inWholeMilliseconds)
    }

    /** Whether the last piece has been heard, which the track has played to the end. */
    private fun hasEnded(track: AudioTrack): Boolean =
        ending.isHeard(position - (played - length).toInt(), timestamp(track), System.nanoTime())

    private fun timestamp(track: AudioTrack): PlayedFrame? {
        val timestamp = AudioTimestamp()
        if (!track.getTimestamp(timestamp)) return null
        return PlayedFrame(timestamp.framePosition.toInt(), timestamp.nanoTime)
    }

    /** Looks whether the awaited sample is heard, and if not, again when it should be. Only while somebody waits. */
    private fun look(isFirst: Boolean) {
        val track = track ?: return // paused, or `release` has resumed the call or does so soon
        val head = track.playbackHeadPosition
        val missing = awaitedSample - heard.samples(playedUntil(head), head, timestamp(track), System.nanoTime())
        if (missing < 0) {
            waitingForSample.also { waitingForSample = null }?.resume(Unit)
        } else {
            handler!!.postDelayed(looking, heard.pause(missing, isFirst).inWholeMilliseconds)
        }
    }

    /** [played] at this newer position. Leaves the count to [feed], which also watches whether the track moves. */
    private fun playedUntil(head: Int) = played + maxOf(head - position, 0)

    /** Returns whether the track is full, or null if it is dead, for example after a change of the output. */
    private fun fill(track: AudioTrack): Boolean? {
        while (true) {
            var start = piecesStart
            var next = 0
            while (next < pieces.size && start + pieces[next].size <= given) start += pieces[next++].size
            // Silence pushes out the end.
            val piece = pieces.getOrNull(next) ?: if (waitingForEnd != null) silence else return false
            val taken = if (piece === silence) 0 else (given - start).toInt()
            val before = playedUntil(track.playbackHeadPosition)
            if (given - before < NEARLY_EMPTY) heard.ranDry(before)
            val count = track.write(piece, taken, piece.size - taken, AudioTrack.WRITE_NON_BLOCKING)
            if (count < 0) return null
            given += count
            if (taken + count < piece.size) return true
        }
    }

    /** The first piece is playing. */
    private fun hasRoom() = ends.size <= 2

    private fun interrupt(error: Exception? = null) {
        if (!released && !paused) onInterruption(error)
    }

    /** The track does not work. A new one may, but not if this was the new one already. */
    private fun fail() {
        val error = if (hasFailed) IllegalStateException("The output stopped working again.") else null
        hasFailed = true
        interrupt(error)
    }

    private fun adjustVolume() {
        val new = volume * (focus?.volume ?: 1f)
        if (track?.setVolume(new) == AudioTrack.SUCCESS) trackVolume = new
    }

    private fun release() {
        if (released) return
        released = true
        close()
        pieces.clear() // they are large, and somebody may keep the player
        val left = synchronized(lock) {
            stopped = true
            handler!!.looper.quitSafely()
            handler = null
            queued.toList().also { queued.clear() }
        }
        listOfNotNull(waitingForRoom, waitingForEnd, waitingForSample).forEach { it.resume(Unit) }
        left.forEach { it() }
    }

    // News about the audio focus, from another thread.

    /** Does nothing if the player has another one by then, after a pause. */
    fun focusLost(lost: AudioFocus) {
        handler?.post { if (focus === lost) interrupt() }
    }

    fun focusVolumeChanged() {
        handler?.post(::adjustVolume)
    }

    companion object {
        val SPEECH: AudioAttributes = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build()

        private val INTERVAL = 20.milliseconds

        /** How long the sound may stand still. A headset may need a while, most of all to begin. */
        private val PATIENCE = 2.5.seconds
        private val PATIENCE_AT_FIRST = 5.seconds

        /** Samples. The output takes some before it really begins, so that the first movement says nothing. */
        private const val BEGINNING = KittenTts.SAMPLE_RATE / 2

        /** Samples. With fewer left, the track may have run dry: it does not always play the very last ones. */
        private const val NEARLY_EMPTY = KittenTts.SAMPLE_RATE / 10

        /** After this long without a movement, a track that is not full waits for more. */
        private val PAUSE = 300.milliseconds
        private val silence = FloatArray(KittenTts.SAMPLE_RATE / 20)
    }
}

/** The [frame] that was heard at a [time] of [System.nanoTime]. Frames are counted as by the track's position. */
internal class PlayedFrame(val frame: Int, val time: Long)

/**
 * Finds out when the last frame has been heard, once the track has played it: a headset is some way behind the track.
 * Is asked at every [interval], and counts these and not the time, since the player's thread may be held up.
 */
internal class EndOfSound(private val interval: Duration) {
    private var looks = 0

    /** How many looks in a row the output has said nothing usable about itself. */
    private var lost = 0
    private var previous: Int? = null

    /**
     * Whether the frame [end] has been heard.
     *
     * [last] is what the output says about itself. If it says nothing, or if that is old or has gone back, for example
     * after a change of the output, a short wait has to do. The differences are also right when the count has started
     * again.
     */
    fun isHeard(end: Int, last: PlayedFrame?, now: Long): Boolean {
        if (interval * looks++ >= LONGEST_DELAY) return true
        val before = previous
        previous = last?.frame
        val age = if (last == null) Duration.INFINITE else (now - last.time).nanoseconds
        if (last == null || age.absoluteValue > 1.seconds || (before != null && last.frame - before < 0)) {
            return interval * lost++ >= USUAL_DELAY
        }
        lost = 0
        val heard = last.frame + (age / 1.seconds * KittenTts.SAMPLE_RATE).toInt()
        return heard - end >= 0
    }

    private companion object {
        val USUAL_DELAY = 250.milliseconds
        val LONGEST_DELAY = 2.seconds
    }
}

/**
 * Works out how much of the speech has been heard at a moment. It is rather a little late than early: a headset is some
 * way behind the track, and may take the place of a loudspeaker at any time.
 */
internal class HeardSound {
    /** Samples. The longest way that the output has been behind the track, and at least the usual one. */
    private var lag = USUAL_LAG

    /** Where the track had run dry. What comes after it is heard later than the samples before it let expect. */
    private var dry = 0L

    /** What the track had played at the latest look, and since when. */
    private var latest = 0L
    private var latestSince = 0L

    /** The track has to be given more after [played] samples, and had nearly none left, or none. */
    fun ranDry(played: Long) {
        dry = played
    }

    /**
     * How many samples have been heard at the time [now], when the track has played [played]. It counts these as [head]
     * itself, which starts again from the other end some day, and [last] does too.
     *
     * [last] is what the output says about itself. It says nothing at first and after a change of the output, and some
     * outputs never do. Then the lag has to do.
     */
    fun samples(played: Long, head: Int, last: PlayedFrame?, now: Long): Long {
        if (played != latest) {
            latest = played
            latestSince = now
        }
        val age = if (last == null) Duration.INFINITE else (now - last.time).nanoseconds
        if (last == null || age.absoluteValue > OLD) {
            return minOf(played, played - lag + samples((now - latestSince).nanoseconds))
        }
        val frame = played - (head - last.frame)
        val heard = minOf(frame + samples(age), if (frame <= dry) dry else played)
            .coerceAtLeast(played - LONGEST_LAG) // the timestamp may stand still for ever
        if (frame > dry) lag = maxOf(lag, played - heard)
        return heard
    }

    /**
     * How long to wait before the next look for a sample that is [missing] samples away: until it should be there.
     * After the first look at most 30 times a second, since the sound may stand still.
     */
    fun pause(missing: Long, isFirst: Boolean): Duration {
        val wait = duration(missing).inWholeMilliseconds.milliseconds + 1.milliseconds
        // Never so that only a moment would be left.
        return if (wait > SELDOM + OFTEN) SELDOM else if (isFirst) wait else maxOf(wait, OFTEN)
    }

    private fun samples(time: Duration) = (time / 1.seconds * KittenTts.SAMPLE_RATE).toLong()

    companion object {
        const val LONGEST_LAG = KittenTts.SAMPLE_RATE * 2L
        private const val USUAL_LAG = KittenTts.SAMPLE_RATE / 4L
        private val OLD = 1.seconds
        private val OFTEN = 34.milliseconds
        private val SELDOM = 250.milliseconds
    }
}

/**
 * The sample with which to go on after a pause, when the track, which began with [begun], had played those before
 * [played], and those before [heard] were heard.
 *
 * What is on its way to a headset is still heard after the track is paused, so this goes back by no more than a fifth
 * of a second. But if the output [isCutOff], nobody hears that.
 */
internal fun placeToResume(begun: Long, played: Long, heard: Long, isCutOff: Boolean): Long =
    maxOf(begun, if (isCutOff) heard else maxOf(heard, played - KittenTts.SAMPLE_RATE / 5))

/**
 * The audio focus of all players together. With one each, two engines that speak at once would take it from each other.
 */
internal class AudioFocus private constructor(private val audio: AudioManager) {
    /** Under the lock. */
    private val players = mutableSetOf<Player>()

    /** Lower while another app has something short to say. */
    @Volatile var volume = 1f
        private set

    /** Not the app's main thread, which may be busy when the sound has to stop. */
    private val thread = HandlerThread("kitten-oxide-focus").apply { start() }

    private val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
        .setAudioAttributes(Player.SPEECH)
        .setOnAudioFocusChangeListener(::changed, Handler(thread.looper))
        .build()

    private fun changed(change: Int) = synchronized(lock) {
        if (change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK || change > 0) {
            volume = if (change > 0) 1f else DUCKED
            players.forEach { it.focusVolumeChanged() }
        } else {
            players.forEach { it.focusLost(this) }
            players.clear()
            abandon() // nothing resumes, so it must not come back
        }
    }

    fun release(player: Player) = synchronized(lock) {
        if (players.remove(player) && players.isEmpty()) abandon()
    }

    private fun abandon() {
        audio.abandonAudioFocusRequest(request)
        thread.quitSafely()
        if (current === this) current = null
    }

    companion object {
        private const val DUCKED = 0.2f
        private val lock = Any()

        /** While a player has it. Not private for the tests. */
        @Volatile var current: AudioFocus? = null
            private set

        /** Null if the system refuses, for example during a call. */
        fun acquire(context: Context, player: Player): AudioFocus? = synchronized(lock) {
            val focus = current ?: AudioFocus(context.getSystemService(AudioManager::class.java)).also {
                if (it.audio.requestAudioFocus(it.request) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
                    it.thread.quit()
                    return null
                }
            }
            current = focus
            focus.players += player
            focus
        }
    }
}
