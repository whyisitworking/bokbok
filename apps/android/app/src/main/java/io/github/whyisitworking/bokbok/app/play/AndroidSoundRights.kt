package io.github.whyisitworking.bokbok.app.play

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.PowerManager

private const val AWAKE_MILLIS = 6 * 60 * 60 * 1000L

class AndroidSoundRights(context: Context) : SoundRights {
    private val context = context.applicationContext
    private val audio = this.context.getSystemService(AudioManager::class.java)
    private val wakeLock = this.context.getSystemService(PowerManager::class.java)
        .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "bokbok:speech")
        .apply { setReferenceCounted(false) }
    private val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
        .setAudioAttributes(speechAttributes)
        // Stops Android from lowering the volume by itself.
        .setWillPauseWhenDucked(true)
        // A short sound, such as a notification's, plays over the speech.
        .setOnAudioFocusChangeListener { change ->
            if (change < 0 && change != AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK) lose(otherCause())
        }
        .build()
    private val headphonesOut = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            if (intent.action == AudioManager.ACTION_AUDIO_BECOMING_NOISY) lose(Cause.HEADPHONES)
        }
    }
    private var held = false

    override var onLost: (Cause) -> Unit = {}

    @Volatile
    override var refusal: Cause = Cause.OTHER_SOUND
        private set

    @Synchronized
    override fun take(): Boolean {
        if (held) return true
        if (audio.requestAudioFocus(focus) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
            refusal = otherCause()
            return false
        }
        context.registerReceiver(headphonesOut, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY))
        wakeLock.acquire(AWAKE_MILLIS)
        held = true
        return true
    }

    @Synchronized
    override fun giveBack() {
        if (!held) return
        held = false
        audio.abandonAudioFocusRequest(focus)
        context.unregisterReceiver(headphonesOut)
        if (wakeLock.isHeld) wakeLock.release()
    }

    private fun otherCause() = if (audio.mode != AudioManager.MODE_NORMAL) Cause.CALL else Cause.OTHER_SOUND

    private fun lose(cause: Cause) {
        synchronized(this) {
            if (!held) return
            giveBack()
        }
        // Outside the lock: the player may call back in.
        onLost(cause)
    }
}
