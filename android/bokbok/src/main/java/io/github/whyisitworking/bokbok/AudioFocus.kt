package io.github.whyisitworking.bokbok

import android.content.Context
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Handler
import android.os.HandlerThread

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
    private val thread = HandlerThread("bokbok-focus").apply { start() }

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
