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

/** Takes what another app sends, hands it to the page and closes at once. */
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
            is Incoming.Text -> parts.page.openText(sent.text, sent.playsAtOnce)
            is Incoming.File -> take(sent.uri)
            null -> {}
        }
        startActivity(Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        finish()
    }

    private fun take(uri: Uri) {
        val app = applicationContext
        val parts = parts
        val name = nameOf(app, uri)
        // The right to read ends with this activity: open now, copy afterwards.
        val stream = try {
            openShared(app, uri)
        } catch (_: IOException) {
            parts.page.show(Sheet.Unreadable(name))
            return
        }
        parts.scope.launch {
            try {
                val file = withContext(Dispatchers.IO) { keep(app, stream) }
                parts.page.openFile(file, name)
            } catch (_: IOException) {
                parts.page.show(Sheet.Unreadable(name))
            }
        }
    }
}
