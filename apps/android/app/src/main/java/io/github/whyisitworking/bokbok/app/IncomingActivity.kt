package io.github.whyisitworking.bokbok.app

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import io.github.whyisitworking.bokbok.app.page.Sheet
import java.io.IOException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Takes what another app sends, hands it to the page and closes. */
class IncomingActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val sent = incoming(
            intent.action,
            intent.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT),
            intent.getCharSequenceExtra(Intent.EXTRA_TEXT),
            @Suppress("DEPRECATION") (intent.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)),
            intent.data,
        )
        when (sent) {
            is Incoming.Text -> {
                parts.page.openText(sent.text, sent.playsAtOnce)
                showApp()
            }
            is Incoming.File -> take(sent.uri)
            null -> showApp()
        }
    }

    private fun showApp() {
        startActivity(Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        finish()
    }

    private fun take(uri: Uri) {
        val app = applicationContext
        val parts = parts
        parts.scope.launch {
            // A file in a cloud drive can take long to name and to open.
            val (name, stream) = withContext(Dispatchers.IO) {
                nameOf(app, uri) to try {
                    openShared(app, uri)
                } catch (_: IOException) {
                    null
                }
            }
            // The activity that takes this one's place does it all again.
            if (isChangingConfigurations) {
                withContext(Dispatchers.IO) { stream?.close() }
                return@launch
            }
            // The right to read ends with this activity, so it stays until the file is open.
            if (!isDestroyed) showApp()
            if (stream == null) {
                parts.page.show(Sheet.Unreadable(name))
                return@launch
            }
            try {
                val file = withContext(Dispatchers.IO) { keep(app, stream) }
                parts.page.openFile(file, name)
            } catch (_: IOException) {
                parts.page.show(Sheet.Unreadable(name))
            }
        }
    }
}
