package io.github.whyisitworking.bokbok.app.data

import io.github.whyisitworking.bokbok.app.voice.DEFAULT_VOICE
import io.github.whyisitworking.bokbok.app.voice.EngineOptions
import io.github.whyisitworking.bokbok.app.voice.Voice
import kotlinx.coroutines.flow.StateFlow

/**
 * @property voice A [Voice.key].
 * @property gpuSeen Whether the graphics chip has ever worked on this phone.
 * @property gpuRefused Whether it could not be started and has never worked: the switch is not shown then.
 */
data class Choices(
    val voice: String = DEFAULT_VOICE.key, val speed: Float = 1f, val options: EngineOptions = EngineOptions(),
    val gpuSeen: Boolean = false, val gpuRefused: Boolean = false,
    val m4a: Boolean = true, val captions: Boolean = false, val openItem: Long? = null,
)

interface Preferences {
    val choices: StateFlow<Choices>
    /** [choices] has the new value when this returns. It is stored a moment later. */
    fun change(edit: (Choices) -> Choices)
}
