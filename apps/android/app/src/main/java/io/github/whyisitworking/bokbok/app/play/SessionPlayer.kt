package io.github.whyisitworking.bokbok.app.play

import android.os.Looper
import android.os.SystemClock
import androidx.annotation.OptIn
import androidx.media3.common.MediaMetadata
import androidx.media3.common.Player
import androidx.media3.common.SimpleBasePlayer
import androidx.media3.common.util.UnstableApi
import com.google.common.util.concurrent.Futures
import com.google.common.util.concurrent.ListenableFuture
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch

private const val JUMP_SECONDS = 10

/** Shows the [SpeechPlayer] to Android: the lock screen, the notification and headset buttons. */
@OptIn(UnstableApi::class)
class SessionPlayer(
    private val player: SpeechPlayer, private val now: StateFlow<NowPlaying>, scope: CoroutineScope,
) : SimpleBasePlayer(Looper.getMainLooper()) {
    /** What Android was told last, from which it counts on by itself. */
    private var told = PlayerState()
    private var toldAt = 0L

    init {
        scope.launch(Dispatchers.Main) {
            // Not with every tick: Android counts the position on by itself.
            combine(player.state, now, ::Pair).distinctUntilChanged { (old, oldNow), (new, newNow) ->
                old.phase == new.phase && old.sentence == new.sentence && old.isLocked == new.isLocked &&
                    (new.total - old.total).absoluteValue <= 1.seconds && oldNow == newNow && !isElsewhere(new.played)
            }.collect { invalidateState() }
        }
    }

    /** Whether a jump took the voice away from where Android takes it to be. */
    private fun isElsewhere(played: Duration): Boolean {
        val passed = if (told.phase == Phase.PLAYING) SystemClock.elapsedRealtime() - toldAt else 0L
        return (played - told.played - passed.milliseconds).absoluteValue > 1.seconds
    }

    override fun getState(): State {
        val state = player.state.value
        told = state
        toldAt = SystemClock.elapsedRealtime()
        val commands = Player.Commands.Builder()
            .addAll(Player.COMMAND_GET_CURRENT_MEDIA_ITEM, Player.COMMAND_GET_METADATA, Player.COMMAND_GET_TIMELINE)
        if (!state.isLocked) commands.addAll(
            Player.COMMAND_PLAY_PAUSE, Player.COMMAND_SEEK_BACK, Player.COMMAND_SEEK_FORWARD,
            Player.COMMAND_SEEK_IN_CURRENT_MEDIA_ITEM,
        )
        val builder = State.Builder()
            .setAvailableCommands(commands.build())
            .setPlayWhenReady(state.phase.isRunning, Player.PLAY_WHEN_READY_CHANGE_REASON_USER_REQUEST)
            .setSeekBackIncrementMs(JUMP_SECONDS * 1_000L)
            .setSeekForwardIncrementMs(JUMP_SECONDS * 1_000L)
        if (state.phase == Phase.EMPTY) return builder.build() // idle, with nothing to show

        val shown = now.value
        val item = MediaItemData.Builder("text")
            .setMediaMetadata(MediaMetadata.Builder().setTitle(shown.title).setArtist(shown.line).build())
            .setDurationUs(state.total.inWholeMicroseconds)
            .setIsSeekable(true)
            .build()
        val played = state.played.inWholeMilliseconds
        return builder
            .setPlaylist(listOf(item))
            .setPlaybackState(
                when (state.phase) {
                    Phase.GETTING_READY -> Player.STATE_BUFFERING
                    Phase.FINISHED -> Player.STATE_ENDED
                    // No notification before the person has pressed Play; Play works from idle too.
                    Phase.READY -> Player.STATE_IDLE
                    else -> Player.STATE_READY
                }
            )
            .setContentPositionMs(
                if (state.phase == Phase.PLAYING) PositionSupplier.getExtrapolating(played, 1f)
                else PositionSupplier.getConstant(played)
            )
            .build()
    }

    override fun handleSetPlayWhenReady(playWhenReady: Boolean): ListenableFuture<*> {
        if (playWhenReady) player.play() else player.pause()
        return Futures.immediateVoidFuture()
    }

    override fun handleSeek(mediaItemIndex: Int, positionMs: Long, seekCommand: Int): ListenableFuture<*> {
        when (seekCommand) {
            Player.COMMAND_SEEK_BACK -> player.jumpBy(-JUMP_SECONDS)
            Player.COMMAND_SEEK_FORWARD -> player.jumpBy(JUMP_SECONDS)
            else -> {
                val total = player.state.value.total.inWholeMilliseconds
                if (total > 0) player.jumpToFraction((positionMs.toFloat() / total).coerceIn(0f, 1f))
            }
        }
        return Futures.immediateVoidFuture()
    }
}
