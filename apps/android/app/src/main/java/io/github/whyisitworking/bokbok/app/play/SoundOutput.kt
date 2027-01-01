package io.github.whyisitworking.bokbok.app.play

/** The phone's loudspeaker for 24 kHz, one channel, 16 bits. Starts paused. */
interface SoundOutput {
    /** Samples heard since the last [flush]. Never goes back in between. */
    val heard: Long
    /** Returns when there is room for them. Also while paused, if there is room. */
    suspend fun write(samples: ShortArray, count: Int)
    fun play()
    fun pause()
    /** Throws away what was not heard yet, and counts from zero. */
    fun flush()
    /** 0 to 1. */
    fun setVolume(volume: Float)
}

/** The right to make sound: Android's audio focus, headphones that stay plugged in, and a processor that stays awake. */
interface SoundRights {
    /** Called once when the right is lost, on any thread. It is given back by then. */
    var onLost: (Cause) -> Unit
    /** False if the system refuses, for example during a call. Then [refusal] says why. Again while it has it: true. */
    fun take(): Boolean
    val refusal: Cause
    fun giveBack()
}
