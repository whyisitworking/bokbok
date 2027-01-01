package io.github.whyisitworking.bokbok.app.save

import kotlin.time.Duration
import kotlinx.coroutines.flow.StateFlow

class SaveRequest(val name: String, val m4a: Boolean, val captions: Boolean)

sealed interface SaveState {
    data object None : SaveState
    data class Making(val made: Duration, val total: Duration) : SaveState
    /** [audio] and [captions] are `content:` addresses, as text so that tests need no Android. */
    data class Done(
        val name: String, val m4a: Boolean, val length: Duration, val audio: String, val captions: String?,
    ) : SaveState
    data class Full(val made: Duration, val total: Duration) : SaveState
    data object Failed : SaveState
}

interface Saver {
    val state: StateFlow<SaveState>
    /** Saves what is open in the player. [text] is that text, for the captions. */
    fun start(request: SaveRequest, text: String)
    fun cancel()
    /** Back to [SaveState.None]. */
    fun dismiss()
}
