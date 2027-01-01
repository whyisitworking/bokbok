package io.github.whyisitworking.bokbok.app.play

import android.app.PendingIntent
import android.content.Intent
import androidx.annotation.OptIn
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.session.CommandButton
import androidx.media3.session.MediaSession
import androidx.media3.session.MediaSessionService
import io.github.whyisitworking.bokbok.app.MainActivity
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.parts
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.cancel

/** Lets the speech go on with the screen locked. Media3 starts and ends the foreground state itself. */
@OptIn(UnstableApi::class)
class PlaybackService : MediaSessionService() {
    private val scope = MainScope()
    private var session: MediaSession? = null

    override fun onCreate() {
        super.onCreate()
        val open = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE,
        )
        session = MediaSession.Builder(this, SessionPlayer(parts.player, parts.nowPlaying, scope))
            .setSessionActivity(open)
            .setMediaButtonPreferences(
                listOf(
                    button(CommandButton.ICON_SKIP_BACK_10, Player.COMMAND_SEEK_BACK, CommandButton.SLOT_BACK, R.string.back_10),
                    button(
                        CommandButton.ICON_SKIP_FORWARD_10, Player.COMMAND_SEEK_FORWARD, CommandButton.SLOT_FORWARD,
                        R.string.forward_10,
                    ),
                )
            )
            .build()
    }

    private fun button(icon: Int, command: Int, slot: Int, name: Int) = CommandButton.Builder(icon)
        .setPlayerCommand(command)
        .setDisplayName(getString(name))
        .setSlots(slot)
        .build()

    override fun onGetSession(controllerInfo: MediaSession.ControllerInfo) = session

    override fun onDestroy() {
        scope.cancel()
        session?.release() // the speech player lives as long as the app
        session = null
        super.onDestroy()
    }
}
