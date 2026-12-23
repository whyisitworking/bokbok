package io.github.whyisitworking.kittenoxide

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.Process
import kotlin.coroutines.Continuation
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.coroutines.suspendCoroutine
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds

/**
 * Where a speech is heard. Each speech has one of its own, so that an old one cannot disturb the sound of a new one.
 *
 * Cancelling does not end the waiting calls, only [stop] does. It has to be called at the end too.
 */
internal interface AudioOutput {
    /** Throws [KittenException.Interrupted] if another app keeps the sound for itself. */
    suspend fun start(onInterruption: () -> Unit)

    /** Returns once fewer than 2 pieces are waiting, or after [stop]. */
    suspend fun enqueue(samples: FloatArray)

    /** Returns once all has been heard, or after [stop]. By then the output and the audio focus are free again. */
    suspend fun finish()

    /** Silent at once. Releases every waiting call. */
    fun stop()
}

/**
 * Plays pieces one right after another, on a thread of its own. Nothing blocks that thread for long: it gives the track
 * what fits, and looks again a little later. So [stop] is served at once.
 */
internal class Player(
    private val context: Context, private val managesAudioFocus: Boolean, private val volume: Float = 1f,
) : AudioOutput {
    /** Guards what follows. */
    private val lock = Any()
    private var stopped = false
    private var handler: Handler? = null

    // On the thread only.

    private var released = false
    private var onInterruption: (() -> Unit)? = null
    private var listening = false
    private var waitingForRoom: Continuation<Unit>? = null
    private var waitingForEnd: Continuation<Unit>? = null

    /** Not private for the tests, as [track]. */
    @Volatile var focus: AudioFocus? = null
        private set

    @Volatile var track: AudioTrack? = null
        private set

    /** Those that the track has not taken yet. It has taken the first [taken] samples of the first one. */
    private val pieces = ArrayDeque<FloatArray>()
    private var taken = 0

    /** How many samples of finished pieces the track has taken, and how many samples it has played. */
    private var written = 0L
    private var played = 0L

    /** The track's own count of what it has played. It starts again from the other end after 49 hours. */
    private var position = 0

    /** How many times in a row the track was full and had not moved. */
    private var stuck = 0

    private val unplugged = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) = interrupt()
    }

    override suspend fun start(onInterruption: () -> Unit) {
        synchronized(lock) {
            if (stopped) return
            val thread = HandlerThread("kitten-oxide-player", Process.THREAD_PRIORITY_AUDIO)
            thread.start()
            handler = Handler(thread.looper)
        }
        onThread { call ->
            this.onInterruption = onInterruption
            try {
                open()
            } catch (e: Exception) {
                return@onThread call.resumeWithException(e)
            }
            call.resume(Unit)
        }
    }

    override suspend fun enqueue(samples: FloatArray) = onThread { call ->
        pieces += samples
        if (hasRoom()) call.resume(Unit) else waitingForRoom = call
    }

    override suspend fun finish() = onThread { waitingForEnd = it }

    override fun stop() {
        val handler = synchronized(lock) {
            stopped = true
            handler
        }
        handler?.postAtFrontOfQueue(::release)
    }

    /** Runs [work] on the thread. It has to resume the call or keep it; [release] resumes those that are kept. */
    private suspend fun onThread(work: (Continuation<Unit>) -> Unit) = suspendCoroutine { call ->
        val handler = synchronized(lock) { handler }
        val queued = handler != null && handler.post { if (released) call.resume(Unit) else work(call) }
        if (!queued) call.resume(Unit) // it has never started, or its thread has ended
    }

    // On the thread.

    private fun open() {
        if (managesAudioFocus) focus = AudioFocus.acquire(context, this) ?: throw KittenException.Interrupted()
        // Only the system can send this one, so the receiver needs no export flag.
        context.registerReceiver(unplugged, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY), null, handler)
        listening = true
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
        this.track = track
        adjustVolume()
        track.play()
        feed()
    }

    /** Gives the track what it can take, and does so again and again. */
    private fun feed() {
        val track = track ?: return // released
        val full = fill(track) ?: return interrupt()

        val before = position
        position = track.playbackHeadPosition
        val moved = position - before // also right when the count has started again
        if (moved > 0) played += moved
        if (waitingForEnd != null && pieces.isEmpty() && played >= written) return release()

        // Counts the looks and not the time: this thread may have been held up. A track that is not full may stand
        // still, because it waits for more.
        stuck = if (full && moved == 0) stuck + 1 else 0
        if (INTERVAL * stuck > PATIENCE) return interrupt()
        handler!!.postDelayed(::feed, INTERVAL.inWholeMilliseconds)
    }

    /** Returns whether the track is full, or null if it is dead, for example after a change of the output. */
    private fun fill(track: AudioTrack): Boolean? {
        while (true) {
            // Silence pushes out the end: a track only begins to play when it is full.
            val piece = pieces.firstOrNull() ?: if (waitingForEnd != null) silence else return false
            val count = track.write(piece, taken, piece.size - taken, AudioTrack.WRITE_NON_BLOCKING)
            if (count < 0) return null
            taken += count
            if (taken < piece.size) return true
            taken = 0
            if (piece === silence) continue
            written += piece.size
            pieces.removeFirst()
            if (hasRoom()) waitingForRoom.also { waitingForRoom = null }?.resume(Unit)
        }
    }

    /** The first piece is playing. */
    private fun hasRoom() = pieces.size <= 2

    private fun interrupt() {
        if (!released) onInterruption?.invoke()
    }

    private fun adjustVolume() {
        track?.setVolume(volume * (focus?.volume ?: 1f))
    }

    private fun release() {
        if (released) return
        released = true
        track?.run {
            pause()
            flush()
            release()
        }
        track = null
        if (listening) context.unregisterReceiver(unplugged)
        focus?.release(this)
        handler!!.looper.quitSafely() // what is queued already still runs
        waitingForRoom?.resume(Unit)
        waitingForEnd?.resume(Unit)
    }

    // News about the audio focus, from another thread.

    fun focusLost() {
        handler?.post(::interrupt)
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

        /** How long the sound may stand still. */
        private val PATIENCE = 1.seconds
        private val silence = FloatArray(KittenTts.SAMPLE_RATE / 20)
    }
}

/**
 * The audio focus of all players together. With one each, two engines that speak at once would take it from each other.
 */
internal class AudioFocus private constructor(private val audio: AudioManager) {
    /** Under the lock. */
    private val players = mutableSetOf<Player>()

    /** Lower while another app has something short to say. */
    @Volatile var volume = 1f
        private set

    private val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
        .setAudioAttributes(Player.SPEECH)
        .setOnAudioFocusChangeListener(::changed, Handler(Looper.getMainLooper()))
        .build()

    private fun changed(change: Int) = synchronized(lock) {
        if (change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK || change > 0) {
            volume = if (change > 0) 1f else DUCKED
            players.forEach { it.focusVolumeChanged() }
        } else {
            players.forEach { it.focusLost() }
            players.clear()
            abandon() // nothing resumes, so it must not come back
        }
    }

    fun release(player: Player) = synchronized(lock) {
        if (players.remove(player) && players.isEmpty()) abandon()
    }

    private fun abandon() {
        audio.abandonAudioFocusRequest(request)
        if (current === this) current = null
    }

    companion object {
        private const val DUCKED = 0.2f
        private val lock = Any()
        private var current: AudioFocus? = null

        /** Null if the system refuses, for example during a call. */
        fun acquire(context: Context, player: Player): AudioFocus? = synchronized(lock) {
            val focus = current ?: AudioFocus(context.getSystemService(AudioManager::class.java)).also {
                if (it.audio.requestAudioFocus(it.request) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) return null
            }
            current = focus
            focus.players += player
            focus
        }
    }
}
