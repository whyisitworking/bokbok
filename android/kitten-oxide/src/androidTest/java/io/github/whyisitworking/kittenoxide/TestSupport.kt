package io.github.whyisitworking.kittenoxide

import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.withTimeout
import org.junit.Assert.fail
import java.io.File
import kotlin.time.Duration.Companion.minutes

/** The model as files, copied out of the test's assets once. */
internal val models: File by lazy {
    val context = InstrumentationRegistry.getInstrumentation().targetContext
    val assets = InstrumentationRegistry.getInstrumentation().context.assets
    File(context.cacheDir, "models").also { folder ->
        folder.mkdirs()
        for (name in assets.list("models")!!) {
            assets.open("models/$name").use { from -> File(folder, name).outputStream().use(from::copyTo) }
        }
    }
}

internal fun pico() = KittenModelFiles(File(models, "pico"))

/** nano, mini or Kokoro. Gradle puts these onto the device and takes them off again. */
internal fun large(model: KittenModel) =
    KittenModelFiles(File("/data/local/tmp/kitten-oxide-models", model.name.lowercase()))

/** Fails rather than hangs. */
internal fun test(body: suspend CoroutineScope.() -> Unit) =
    runBlocking { withTimeout(2.minutes) { supervisorScope { body() } } }

internal suspend inline fun <reified E : Throwable> assertThrows(crossinline body: suspend () -> Unit): E {
    try {
        body()
    } catch (e: Throwable) {
        if (e is E) return e
        throw e
    }
    fail("${E::class.simpleName} expected")
    error("not reached")
}
