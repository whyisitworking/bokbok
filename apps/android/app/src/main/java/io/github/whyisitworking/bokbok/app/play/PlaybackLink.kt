package io.github.whyisitworking.bokbok.app.play

import android.content.ComponentName
import android.content.Context
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.LifecycleOwner
import androidx.media3.session.MediaController
import androidx.media3.session.SessionToken
import com.google.common.util.concurrent.ListenableFuture

/** Keeps the service connected while the activity is visible, so that Android lets it go on afterwards. */
class PlaybackLink(private val context: Context) : DefaultLifecycleObserver {
    private var controller: ListenableFuture<MediaController>? = null

    override fun onStart(owner: LifecycleOwner) {
        val token = SessionToken(context, ComponentName(context, PlaybackService::class.java))
        controller = MediaController.Builder(context, token).buildAsync()
    }

    override fun onStop(owner: LifecycleOwner) {
        controller?.let(MediaController::releaseFuture)
        controller = null
    }
}
