package io.github.whyisitworking.bokbok

import android.content.Context
import android.media.MediaExtractor
import android.media.MediaFormat
import android.system.Os
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.withContext
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.seconds
import kotlin.time.measureTime
import kotlin.time.measureTimedValue

class EngineTest {
    /** At least 4 pieces. */
    private val text = "One more sentence about the kitten and the moon. ".repeat(40)

    /** For answers that must not wait for the piece that is being computed. Kokoro's takes seconds. */
    private val answerLimit = 1.seconds

    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext
    private val opened = mutableListOf<BokbokTts>()

    @After fun closeAll() = opened.forEach { it.close() }

    @Test fun sameSamplesAsTheCApi() = test {
        assertSame(speakWithTheCApi("Hello there."), open().stream("Hello there.").toList())
    }

    @Test fun voicesStartWithTheDefault() = test {
        // Two engines, since the noise in the voice moves on with every piece of an engine.
        val (tts, other) = open() to open()
        assertEquals(4, tts.voices.size)
        assertEquals(tts.voices, BokbokModel.PICO.voices.map { it.name })
        val byDefault = tts.stream("Hello there.").toList()
        assertSame(byDefault.map { it.samples }, other.stream("Hello there.", voice = other.voices[0]).toList())
    }

    @Test fun computesOnlyOnDemand() = test {
        val expected = speakWithTheCApi(text)
        assertTrue(expected.size >= 4)
        val tts = open()
        tts.stream(text).take(1).collect { first ->
            assertArrayEquals(expected[0], first.samples, 0f)
            delay(1.seconds)

            // What the engine makes next tells how many pieces the stream has already taken from it.
            val (piece, waited) = measureTimedValue { tts.engine.next(tts.engine.newest!!)!! }
            assertTrue(waited >= piece.computing)
            val computed = expected.indexOfFirst { it.contentEquals(piece.speech.samples) }
            assertTrue("$computed pieces", computed in 1..2)
        }
    }

    @Test fun newestWins() = test {
        val tts = open()
        var pieces = 0
        var secondCompleted = false
        assertThrows<BokbokException.Replaced> {
            tts.stream(text).collect {
                pieces++
                secondCompleted = tts.stream("Hello there.").toList().isNotEmpty()
            }
        }
        assertEquals(1, pieces)
        assertTrue(secondCompleted)
    }

    @Test fun newestWinsWhileComputing() = test {
        val tts = open(large(BokbokModel.KOKORO))
        val first = computing(tts)
        val second = async(Dispatchers.Default) { tts.stream("Hello there.").toList() }
        val waited = measureTime { assertThrows<BokbokException.Replaced> { first.await() } }
        assertTrue("$waited", waited < answerLimit)
        assertTrue(second.await().isNotEmpty())
    }

    @Test fun abandonedStreamDoesNotBlock() = test {
        val tts = open()
        tts.stream(text).first()
        assertTrue(tts.stream("Hello there.").toList().isNotEmpty())
    }

    @Test fun collectingAgainBeginsAnew() = test {
        val stream = open().stream("Hello there.")
        assertTrue(stream.toList().isNotEmpty())
        assertTrue(stream.toList().isNotEmpty())
    }

    @Test fun cancelEndsWithCancellation() = test {
        val tts = open(large(BokbokModel.KOKORO))
        val speech = computing(tts)
        val waited = measureTime {
            speech.cancel()
            assertThrows<CancellationException> { speech.await() }
            speech.join() // the collector itself has ended too
        }
        assertTrue("$waited", waited < answerLimit)
        assertTrue(tts.stream("Hello there.").toList().isNotEmpty())
    }

    @Test fun closeReturnsAtOnce() = test {
        val tts = open(large(BokbokModel.KOKORO))
        val speech = computing(tts)
        val waited = measureTime { tts.close() }
        assertTrue("$waited", waited < answerLimit)
        assertThrows<BokbokException.Closed> { speech.await() }
        assertThrows<BokbokException.Closed> { tts.stream("Hello there.").toList() }
        tts.close()
        assertEquals(28, tts.voices.size)
        assertEquals(Accelerator.CPU, tts.accelerator)
    }

    @Test fun cancelledOpeningReturnsAtOnce() = test {
        // Preparing a GPU takes some tenths of a second.
        val opening = async(Dispatchers.Default) { open(accelerator = Accelerator.GPU) }
        delay(20.milliseconds)
        val waited = measureTime {
            opening.cancel()
            opening.join()
        }
        assertTrue("$waited", waited < 200.milliseconds)
        assertTrue(open().stream("Hello there.").toList().isNotEmpty())
    }

    @Test fun manyThreadsAtOnce() = test {
        val tts = open()
        supervisorScope {
            val requests = List(200) { i ->
                async(Dispatchers.Default) {
                    delay((i * 3).milliseconds)
                    tts.stream("Hello there.").toList()
                }
            }
            requests.forEachIndexed { i, request ->
                if (i % 3 == 0) request.cancel()
                if (i == 150) tts.close()
                try {
                    request.await()
                } catch (_: BokbokException.Replaced) {
                } catch (_: BokbokException.Closed) {
                } catch (_: CancellationException) {
                }
            }
        }
        assertThrows<BokbokException.Closed> { tts.stream("Hello there.").toList() }
    }

    @Test fun oddTexts() = test {
        val tts = open()
        assertTrue(tts.stream("").toList().isEmpty())
        for (text in listOf(" \n", "...", "🙂", "a\u0000b")) tts.stream(text).toList()

        // The text goes on after a NUL, where C would end it.
        assertSame(speakWithTheCApi("Hello there."), open().stream("Hello\u0000 there.").toList())
        val whole = tts.stream("Hello\u0301 there my friend.").toList().sumOf { it.samples.size }
        val withNul = tts.stream("Hello\u0000\u0301 there my friend.").toList().sumOf { it.samples.size }
        assertTrue(abs(withNul - whole) < whole / 5)
    }

    // Saving

    /** The system can read it, and it is what the engine has made. */
    @Test fun savesWhatItSays() = test {
        val file = File(context.cacheDir, "speech.wav").apply { writeText("old") }
        try {
            val expected = speakWithTheCApi(text)
            val result = open().save(text, file)
            val size = expected.sumOf { it.size }
            assertEquals(duration(size.toLong()), result.audio)
            assertTrue(result.computing > Duration.ZERO)
            assertTrue(result.firstAudio in Duration.ZERO..result.computing + 1.seconds)

            val bytes = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(44 + 2 * size, bytes.capacity())
            bytes.position(44)
            for (sample in expected.asSequence().flatMap { it.asSequence() }) {
                assertEquals(sample, bytes.getShort() / 32767f, 0.51f / 32767)
            }

            val extractor = MediaExtractor()
            try {
                extractor.setDataSource(file.path)
                val format = extractor.getTrackFormat(0)
                assertEquals(BokbokTts.SAMPLE_RATE, format.getInteger(MediaFormat.KEY_SAMPLE_RATE))
                assertEquals(1, format.getInteger(MediaFormat.KEY_CHANNEL_COUNT))
                val read = format.getLong(MediaFormat.KEY_DURATION).microseconds
                assertTrue("$read", (read - result.audio).absoluteValue < 1.milliseconds)
            } finally {
                extractor.release()
            }
        } finally {
            file.delete()
        }
    }

    @Test fun stoppedSavingLeavesNoFile() = test {
        val folder = File(context.cacheDir, "saving").apply { deleteRecursively(); mkdirs() }
        try {
            val tts = open()
            val saving = async(Dispatchers.Default) { tts.save(text, File(folder, "speech.wav")) }
            while (folder.list()!!.isEmpty()) delay(1.milliseconds)
            tts.stop()
            assertThrows<CancellationException> { saving.await() }
            assertEquals(emptyList<String>(), folder.list()!!.toList())
            tts.save("Hello there.", File(folder, "speech.wav"))
            assertEquals(listOf("speech.wav"), folder.list()!!.toList())
        } finally {
            folder.deleteRecursively()
        }
    }

    // Words

    /** With characters of every length before them, and what is not sent as it is. */
    @Test fun wordsAndTheirSources() = test {
        val text = "Café 🙂 nai\u0308ve\u0000 dogs \uD83D cost $5 — 猫 really."
        val words = open().stream(text).toList().flatMap { it.words }
        Log.i("BokbokTest", words.joinToString { "$it from \"${text.substring(it.source)}\"" })
        val sources = listOf("Café", "🙂 nai\u0308ve", "dogs", "cost", "$5 —", "$5 —", "really.")
        assertEquals(sources, words.map { text.substring(it.source) })
        assertEquals(listOf("cost", "five", "dollars", "really."), words.drop(3).map { it.text })
    }

    /** More words than there is room for local references in a native call, several times over. */
    @Test fun wordsOfALongText() = test {
        val pieces = open().stream(text).toList()
        assertTrue(pieces.size >= 4)
        val words = pieces.flatMap { it.words }
        assertEquals(Regex("\\S+").findAll(text).map { it.value }.toList(), words.map { text.substring(it.source) })
        assertEquals(Regex("\\S+").findAll(text).map { it.range }.toList(), words.map { it.source })
        assertEquals(words.map { text.substring(it.source) }, words.map { it.text })

        // The times count from the start of the speech, and each word is within its piece.
        var samples = 0L
        for (piece in pieces) {
            val start = duration(samples)
            samples += piece.samples.size
            assertTrue(piece.words.isNotEmpty())
            for (word in piece.words) assertTrue("$word", start <= word.start && word.end <= duration(samples))
        }
        assertTrue(words.all { it.start < it.end })
        assertTrue(words.zipWithNext().all { (one, next) -> one.start < next.start })
    }

    @Test fun nothingToSayHasNoWords() = test {
        val tts = open()
        for (text in listOf("...", "🙂", " \n")) {
            assertEquals(text, emptyList<String>(), tts.stream(text).toList().flatMap { it.words }.map { it.text })
        }
    }

    @Test fun badInput() = test {
        val tts = open()
        val error = assertThrows<BokbokException.UnknownVoice> { tts.stream("Hello there.", voice = "nobody").toList() }
        assertEquals("nobody", error.voice)
        for (speed in listOf(0.69f, 4.01f, Float.NaN)) {
            val wrong = assertThrows<BokbokException.SpeedOutOfRange> {
                tts.stream("Hello there.", speed = speed).toList()
            }
            assertEquals(speed, wrong.speed, 0f)
        }
        for (speed in listOf(0.7f, 4f)) {
            assertTrue(tts.stream("Hello there.", voice = "ELEANOR", speed = speed).toList().isNotEmpty())
        }
    }

    @Test fun aMixIsAVoiceOfItsOwn() = test {
        suspend fun speak(voice: String) =
            open().use { tts -> tts.stream("Who is speaking now?", voice).toList().flatMap { it.samples.toList() } }
        val mix = speak("otis+eleanor")
        assertEquals(mix, speak("Otis:5 + Eleanor:5"))
        for (other in listOf("otis", "eleanor", "otis:70+eleanor:30")) assertNotEquals(mix, speak(other))
    }

    @Test fun badInputDoesNotEndTheSpeech() = test {
        val tts = open()
        var pieces = 0
        tts.stream(text).take(2).collect {
            assertThrows<BokbokException.UnknownVoice> { tts.stream("Hello there.", voice = "nobody").toList() }
            assertThrows<BokbokException.SpeedOutOfRange> { tts.stream("Hello there.", speed = 5f).toList() }
            pieces++
        }
        assertEquals(2, pieces)
    }

    @Test fun missingAndDamagedModels() = test {
        // The name shows that paths survive the way to C.
        val folder = File(context.cacheDir, "Kätzchen 🙂").apply { deleteRecursively(); mkdirs() }
        try {
            val link = { name: String -> Os.symlink(File(models, name).path, File(folder, name).path) }
            val files = BokbokModelFiles(File(folder, "pico"))
            link("pico.ktw")
            link("en_frontend.ktf")
            val missing = assertThrows<BokbokException.ModelMissing> { open(files) }
            assertEquals("pico_en.ktv", missing.file)

            link("pico_en.ktv")
            assertTrue(open(files).stream("Hello there.").toList().isNotEmpty())

            File(folder, "pico.ktw").delete()
            File(folder, "pico.ktw").writeBytes(ByteArray(100))
            val damaged = assertThrows<BokbokException.ModelDamaged> { open(files) }
            assertTrue(damaged.message!!, damaged.message!!.endsWith(": pico.ktw: not a KTW1 file"))
        } finally {
            folder.deleteRecursively()
        }
    }

    /** Half of the numbers are zero, which shows only when it speaks. */
    @Test fun damageThatShowsLate() = test {
        val folder = File(context.cacheDir, "half").apply { deleteRecursively(); mkdirs() }
        try {
            for (name in models.list()!!) File(models, name).copyTo(File(folder, name))
            RandomAccessFile(File(folder, "pico.ktw"), "rw").use {
                val size = it.length()
                it.setLength(size / 2)
                it.setLength(size)
            }
            val tts = open(BokbokModelFiles(File(folder, "pico")))
            for (speak in listOf<suspend () -> Unit>({ tts.stream("Hi.").toList() }, { tts.speak("Hi.") })) {
                val error = assertThrows<BokbokException.ModelDamaged> { speak() }
                assertTrue(error.message!!, error.message!!.endsWith(": pico.ktw: the model made no valid sound"))
            }
            // A failure is not the end of the text, whatever the error's text says.
            val native = Native.open(File(folder, "pico").path.toByteArray(), 2)
            try {
                assertEquals(0, Native.start(native, "Hi.".toByteArray(), null, 1f))
                val piece = arrayOfNulls<FloatArray>(1)
                assertEquals(listOf(-1, 0), List(2) { Native.next(native, piece) })
                assertNull(piece[0])
            } finally {
                Native.free(native)
            }
        } finally {
            folder.deleteRecursively()
        }
    }

    @Test fun voiceWithANumberThatIsNone() = test {
        val folder = File(context.cacheDir, "voice").apply { deleteRecursively(); mkdirs() }
        try {
            for (name in models.list()!!) File(models, name).copyTo(File(folder, name))
            RandomAccessFile(File(folder, "pico_en.ktv"), "rw").use {
                it.seek(it.length() - Float.SIZE_BYTES)
                it.writeInt(-1) // not a number, in either order of the bytes
            }
            val error = assertThrows<BokbokException.ModelDamaged> { open(BokbokModelFiles(File(folder, "pico"))) }
            assertTrue(error.message!!, ": pico_en.ktv: " in error.message!!)
        } finally {
            folder.deleteRecursively()
        }
    }

    /** The files may be good: whoever takes this for damage deletes them, and downloads them again. */
    @Test fun systemErrorsAreNotDamage() = test {
        val folder = File(context.cacheDir, "unreadable").apply { deleteRecursively(); mkdirs() }
        try {
            val names = models.list()!!
            for (name in names) File(models, name).copyTo(File(folder, name))
            for (name in names) {
                val file = File(folder, name)
                assertTrue(file.setReadable(false))
                val error = assertThrows<BokbokException.Engine> { open(BokbokModelFiles(File(folder, "pico"))) }
                assertTrue(error.message!!, error.message!!.endsWith(": $name: Permission denied (os error 13)"))
                assertTrue(file.setReadable(true))
            }
        } finally {
            folder.deleteRecursively()
        }
    }

    @Test fun emptyFilesAreDamaged() = test {
        val folder = File(context.cacheDir, "empty")
        try {
            for (empty in models.list()!!) {
                folder.deleteRecursively()
                folder.mkdirs()
                for (name in models.list()!!) {
                    if (name != empty) Os.symlink(File(models, name).path, File(folder, name).path)
                }
                File(folder, empty).createNewFile()
                val error = assertThrows<BokbokException.ModelDamaged> { open(BokbokModelFiles(File(folder, "pico"))) }
                assertTrue(error.message!!, ": $empty: " in error.message!!)
            }
        } finally {
            folder.deleteRecursively()
        }
    }

    @Test fun twoEngines() = test {
        val (one, two) = open() to open()
        val first = async { one.stream(text).toList() }
        val second = async { two.stream("Hello there.").toList() }
        assertSame(speakWithTheCApi(text), first.await())
        assertSame(speakWithTheCApi("Hello there."), second.await())

        one.close()
        val third = open()
        assertTrue(two.stream("Hello there.").toList().isNotEmpty())
        assertSame(speakWithTheCApi("Hello there."), third.stream("Hello there.").toList())
    }

    @Test fun cpuIsTheDefault() = test {
        val tts = open()
        assertEquals(Accelerator.CPU, tts.accelerator)
        assertNull(tts.acceleratorProblem)
    }

    @Test fun gpuSpeaksOrSaysWhyNot() = test {
        for (precision in Precision.entries) {
            val tts = open(precision = precision, accelerator = Accelerator.GPU)
            Log.i("BokbokTest", "$precision: ${tts.accelerator}, problem: ${tts.acceleratorProblem}")
            if (tts.accelerator == Accelerator.GPU) {
                assertNull(tts.acceleratorProblem)
            } else {
                assertFalse(tts.acceleratorProblem.isNullOrBlank())
            }
            val seconds = tts.stream(text).toList().sumOf { it.samples.size } / BokbokTts.SAMPLE_RATE
            assertTrue("$seconds s", seconds > 60)
            Log.i("BokbokTest", "$precision: ended on ${tts.accelerator}")
            val hasGpu = tts.accelerator == Accelerator.GPU
            tts.close()
            // Without the fallback, nobody else decides.
            val strict = runCatching {
                BokbokTts.open(context, pico(), precision = precision, accelerator = Accelerator.GPU).close()
            }.exceptionOrNull()
            if (hasGpu) assertNull(strict) else assertTrue("$strict", strict is BokbokException.AcceleratorFailed)
        }
    }

    /** As an app does it: the thread that draws must stay free. */
    @Test fun speaksFromTheMainThread() = test {
        withContext(Dispatchers.Main) {
            assertTrue(open().stream("Hello there.").toList().isNotEmpty())
        }
    }

    @Test fun isSupported() = assertTrue(BokbokTts.isSupported)

    @Test fun licences() {
        val text = BokbokTts.licences(context)
        val names = listOf(
            "Apache License", "Chatterbox", "Perth", "CosyVoice", "WeNet", "ESPnet", "Matcha-TTS", "HiFi-GAN",
            "Resemble AI", "Mobvoi",
        )
        assertEquals(emptyList<String>(), names.filter { it !in text })
    }

    // Helpers

    private suspend fun open(
        files: BokbokModelFiles = pico(), precision: Precision = Precision.EXACT,
        accelerator: Accelerator = Accelerator.CPU,
    ): BokbokTts = BokbokTts.open(context, files, precision = precision, accelerator = accelerator, cpuFallback = true)
        .also { synchronized(opened) { opened += it } }

    /** A coroutine that reads a text, has its short first piece and is computing the long second one. */
    private suspend fun CoroutineScope.computing(tts: BokbokTts): Deferred<Unit> {
        val started = CompletableDeferred<Unit>()
        val speech = async(Dispatchers.Default) { tts.stream("Hello there.\n\n$text").collect { started.complete(Unit) } }
        started.await()
        delay(20.milliseconds)
        return speech
    }

    private fun assertSame(expected: List<FloatArray>, pieces: List<SpeechPiece>) {
        val actual = pieces.map { it.samples }
        assertTrue(expected.isNotEmpty())
        assertEquals(expected.map { it.size }, actual.map { it.size })
        expected.zip(actual).forEach { (one, other) -> assertArrayEquals(one, other, 0f) }
    }

    /** The pieces of a text from a new engine, without the package's own. */
    private fun speakWithTheCApi(text: String): List<FloatArray> {
        assertTrue(Native.loaded)
        val tts = Native.open(pico().path.path.toByteArray(), 2)
        assertTrue(Native.lastError().decodeToString(), tts != 0L)
        try {
            assertEquals(0, Native.start(tts, text.toByteArray(), null, 1f))
            val piece = arrayOfNulls<FloatArray>(1)
            var status = 0
            val pieces = generateSequence {
                status = Native.next(tts, piece)
                if (status > 0) piece[0] else null
            }.toList()
            assertEquals(Native.lastError().decodeToString(), 0, status)
            return pieces
        } finally {
            Native.free(tts)
        }
    }
}
