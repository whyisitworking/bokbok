package io.github.whyisitworking.bokbok.app

import android.Manifest
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.ParcelFileDescriptor
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.rule.GrantPermissionRule
import io.github.whyisitworking.bokbok.app.save.AudioWriter
import io.github.whyisitworking.bokbok.app.save.DownloadFolder
import io.github.whyisitworking.bokbok.app.save.M4aWriter
import io.github.whyisitworking.bokbok.app.save.WavWriter
import java.io.File
import java.nio.ByteOrder
import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.JUnit4

@RunWith(JUnit4::class)
class AudioFilesTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    @get:Rule val storage: GrantPermissionRule =
        if (Build.VERSION.SDK_INT < 29) GrantPermissionRule.grant(Manifest.permission.WRITE_EXTERNAL_STORAGE) else GrantPermissionRule.grant()

    /** Three seconds of silence with a click at two seconds. */
    private fun write(target: DownloadFolder.Target, writer: AudioWriter) {
        val samples = ShortArray(72_000).also { for (i in 48_000 until 48_240) it[i] = if (i % 2 == 0) 20_000 else -20_000 }
        writer.use { for (i in samples.indices step 7_000) it.write(samples.copyOfRange(i, minOf(i + 7_000, 72_000)), minOf(7_000, 72_000 - i)); it.finish() }
    }
    /** Length and the place of the loudest sample, in seconds. */
    private fun listen(uri: Uri): Pair<Double, Double> {
        val extractor = MediaExtractor().apply { setDataSource(context, uri, null); selectTrack(0) }
        val format = extractor.getTrackFormat(0)
        val decoder = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
        decoder.configure(format, null, null, 0); decoder.start()
        val info = MediaCodec.BufferInfo()
        var ended = false; var loudest = 0; var place = 0.0; var end = 0.0
        while (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM == 0) {
            if (!ended) decoder.dequeueInputBuffer(10_000).takeIf { it >= 0 }?.let { index ->
                val size = extractor.readSampleData(decoder.getInputBuffer(index)!!, 0)
                ended = size < 0
                decoder.queueInputBuffer(index, 0, maxOf(size, 0), maxOf(extractor.sampleTime, 0), if (ended) MediaCodec.BUFFER_FLAG_END_OF_STREAM else 0)
                extractor.advance()
            }
            val index = decoder.dequeueOutputBuffer(info, 10_000)
            if (index < 0) continue
            val samples = decoder.getOutputBuffer(index)!!.order(ByteOrder.nativeOrder()).asShortBuffer()
            val start = info.presentationTimeUs / 1e6
            for (i in 0 until info.size / 2) {
                val loud = abs(samples.get(i).toInt())
                if (loud > loudest) { loudest = loud; place = start + i / 24_000.0 }
            }
            if (info.size > 0) end = start + info.size / 2 / 24_000.0
            decoder.releaseOutputBuffer(index, false)
        }
        decoder.release(); extractor.release()
        return end to place
    }

    @Test fun bothFormatsHaveTheRightLengthAndPlace() {
        for ((extension, make) in listOf<Pair<String, (ParcelFileDescriptor) -> AudioWriter>>("m4a" to ::M4aWriter, "wav" to ::WavWriter)) {
            val target = DownloadFolder(context).create("Bokbok test", extension)
            write(target, make(target.file))
            val uri = Uri.parse(target.show())
            val (length, click) = listen(uri)
            assertEquals(extension, 3.0, length, if (extension == "m4a") 0.15 else 0.1) // AAC ends in some silence
            assertEquals(extension, 2.0, click, 0.1) // captions stay in step
            context.contentResolver.delete(uri, null, null)
        }
    }

    @Test fun aSecondFileDoesNotReplaceTheFirst() {
        val folder = DownloadFolder(context)
        val first = folder.create("Same name", "wav").also { write(it, WavWriter(it.file)) }; val one = first.show()
        val second = folder.create("Same name", "wav").also { write(it, WavWriter(it.file)) }; val two = second.show()
        assertNotEquals(first.name, second.name)
        listOf(one, two).forEach { context.contentResolver.delete(Uri.parse(it), null, null) }
    }

    @Test fun nothingStaysAfterCancelling() {
        val target = DownloadFolder(context).create("Cancelled", "wav")
        target.delete()
        if (Build.VERSION.SDK_INT < 29) {
            val folder = File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "Bokbok")
            assertTrue(folder.listFiles().orEmpty().none { "Cancelled" in it.name })
        }
    }
}
