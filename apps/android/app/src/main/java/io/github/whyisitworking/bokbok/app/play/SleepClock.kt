package io.github.whyisitworking.bokbok.app.play

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch

class SleepClock(private val scope: CoroutineScope, private val player: SpeechPlayer) : SleepTimer {
    override val state = MutableStateFlow<Sleep>(Sleep.Off)
    private var counting: Job? = null

    override fun set(sleep: Sleep) {
        counting?.cancel()
        state.value = sleep
        if (sleep !is Sleep.Minutes) return
        counting = scope.launch {
            var seconds = sleep.left * 60
            while (seconds > 0) {
                delay(1_000)
                if (player.state.value.phase != Phase.PLAYING) continue // a pause does not use it up
                seconds--
                if (seconds > 0) state.value = Sleep.Minutes((seconds + 59) / 60)
            }
            state.value = Sleep.Off
            player.fadeOut()
        }
    }

    override fun stopsAtChapterEnd(): Boolean {
        if (state.value != Sleep.EndOfChapter) return false
        state.value = Sleep.Off
        return true
    }
}
