package io.github.whyisitworking.bokbok.app.save

import android.content.Context
import androidx.work.CoroutineWorker
import androidx.work.WorkerParameters
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.parts
import io.github.whyisitworking.bokbok.app.workNotification
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

// Downloads use 100 and up.
private const val NOTIFICATION = 200

class SaveWorker(context: Context, parameters: WorkerParameters) : CoroutineWorker(context, parameters) {
    override suspend fun doWork(): Result = coroutineScope {
        val saver = applicationContext.parts.saver as AppSaver
        val report = launch {
            saver.state.collect {
                if (it is SaveState.Making) {
                    show(if (it.total.isPositive()) (it.made / it.total).toFloat() else null)
                    delay(500)
                }
            }
        }
        // Nothing is waiting if the app was killed and started again.
        saver.run()
        report.cancel()
        Result.success()
    }

    /** In the background Android may refuse it, and then the work goes on without. */
    private suspend fun show(fraction: Float?) {
        val title = applicationContext.getString(R.string.saving)
        runCatching { setForeground(workNotification(applicationContext, NOTIFICATION, title, fraction)) }
    }
}
