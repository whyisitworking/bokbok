package io.github.whyisitworking.bokbok.app.play

import io.github.whyisitworking.bokbok.app.voice.Word
import java.io.Closeable
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sign

/** Sound for one sentence, or a part of it. [words]: source in the whole text, times from the beginning of the sentence. */
class Part(val sentence: Int, val samples: ShortArray, val words: List<Word>, val isComplete: Boolean)

/** As the library writes WAV files. */
fun toPcm(samples: FloatArray): ShortArray = ShortArray(samples.size) {
    val x = samples[it] * 32767
    // Halves go away from zero; NaN becomes 0 in toInt().
    (x + 0.5f * x.sign).toInt().coerceIn(-32768, 32767).toShort()
}

/** On disk: 16 bits, 24 kHz, one channel. For any thread. Throws `IOException` if the phone is full. */
class SoundStore(private val file: File, override val sentences: Int) : MadeSound, Closeable {
    private class Entry(val start: Long) {
        var size = 0
        val words = mutableListOf<Word>()
        var isComplete = false
    }

    private val data = RandomAccessFile(file, "rw")
    private val entries = arrayOfNulls<Entry>(sentences)
    private var end = 0L
    private var last: Entry? = null

    /** Continues the sentence if it is the one added last and not complete; begins it if it is new; else does nothing. */
    @Synchronized
    fun add(part: Part) {
        val old = entries[part.sentence]
        if (old != null && (old !== last || old.isComplete)) return
        val bytes = ByteBuffer.allocate(part.samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        bytes.asShortBuffer().put(part.samples)
        // Nothing is noted before the write succeeds, so a full phone leaves the store as it was.
        data.seek(end)
        data.write(bytes.array())
        val entry = old ?: Entry(end)
        end += bytes.capacity()
        entry.size += part.samples.size
        entry.words += part.words
        entry.isComplete = part.isComplete
        entries[part.sentence] = entry
        last = entry
    }

    @Synchronized
    fun isComplete(sentence: Int): Boolean = entries[sentence]?.isComplete == true

    /** Forgets a sentence of which only a part is there. */
    @Synchronized
    fun dropIncomplete() {
        for (i in entries.indices) if (entries[i]?.isComplete == false) entries[i] = null
    }

    /** The first that is not complete, from [from] on, or null. */
    @Synchronized
    fun firstMissing(from: Int): Int? = (from until sentences).firstOrNull { !isComplete(it) }

    @Synchronized
    override fun size(sentence: Int): Int = entries[sentence]?.size ?: 0

    @Synchronized
    override fun read(sentence: Int, from: Int, into: ShortArray): Int {
        val entry = entries[sentence] ?: return 0
        val count = minOf(into.size, entry.size - from)
        if (count <= 0) return 0
        val bytes = ByteArray(count * 2)
        data.seek(entry.start + from * 2L)
        data.readFully(bytes)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(into, 0, count)
        return count
    }

    @Synchronized
    override fun words(sentence: Int): List<Word> = entries[sentence]?.words?.toList().orEmpty()

    /** Closes and deletes the file. */
    @Synchronized
    override fun close() {
        data.close()
        file.delete()
    }
}
