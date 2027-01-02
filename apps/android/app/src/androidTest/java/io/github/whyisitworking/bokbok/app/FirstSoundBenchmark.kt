package io.github.whyisitworking.bokbok.app

import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.ChatterboxModel
import io.github.whyisitworking.bokbok.app.voice.EngineOptions
import io.github.whyisitworking.bokbok.app.voice.LibraryEngines
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.builtInVoices
import io.github.whyisitworking.bokbok.download.download
import io.github.whyisitworking.bokbok.fromAssets
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

private const val TEXT = "Hello there. I am Otis, and I speak from your phone, with no internet."

/** How long until the first sound. Run with `measure=true` and `models=PICO,NANO`; the lines are in the log. */
@RunWith(JUnit4::class)
class FirstSoundBenchmark {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val arguments = InstrumentationRegistry.getArguments()

    @Test fun measure() = runBlocking {
        assumeTrue(arguments.getString("measure") == "true")
        val engines = LibraryEngines(context, context.noBackupFilesDir)
        for (model in arguments.getString("models").orEmpty().split(',').map { Model.valueOf(it.trim()) }) {
            // The files come first, so that the time to open does not count a download or a copy.
            when (model) {
                Model.PICO -> BokbokModel.PICO.fromAssets(context)
                Model.CHATTERBOX -> ChatterboxModel.NANO.download(context)
                Model.TURBO -> ChatterboxModel.TURBO.download(context)
                else -> BokbokModel.valueOf(model.name).download(context)
            }
            val voice = builtInVoices(model).first()
            for (gpu in listOf(false, true)) for (fast in listOf(false, true)) {
                engines.close()
                var from = SystemClock.elapsedRealtime()
                val engine = engines.get(voice, EngineOptions(gpu = gpu, fast = fast))
                val open = SystemClock.elapsedRealtime() - from
                val times = List(7) {
                    from = SystemClock.elapsedRealtime()
                    engine.stream(TEXT, voice, 1f).first()
                    SystemClock.elapsedRealtime() - from
                }
                val median = times.drop(1).sorted().let { (it[2] + it[3]) / 2 }
                Log.i(
                    "FirstSound",
                    "${model.name} gpu=$gpu fast=$fast usesGpu=${engine.usesGpu} open=$open " +
                        "cold=${times.first()} median=$median all=$times",
                )
            }
        }
        engines.close()
    }
}
