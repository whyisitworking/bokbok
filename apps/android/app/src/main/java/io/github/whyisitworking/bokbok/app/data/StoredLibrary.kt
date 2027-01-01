package io.github.whyisitworking.bokbok.app.data

import android.content.Context
import android.util.AtomicFile
import androidx.room.withTransaction
import io.github.whyisitworking.bokbok.app.books.BookChapter
import java.io.File
import java.io.IOException
import kotlin.math.roundToInt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.withContext

/** The rows are in the database; the texts are files, because a long row cannot be read. */
class StoredLibrary(
    context: Context, private val database: BokbokDatabase, private val now: () -> Long = System::currentTimeMillis,
) : Library {
    private val folder = File(context.filesDir, "items")
    private val dao = database.items()

    override val recent: Flow<List<Item>> = dao.recent().map { rows -> rows.map { it.toItem() } }

    override suspend fun find(id: Long): Item? = dao.find(id)?.toItem()

    // The transaction keeps the row unseen until its file is there, and lets one writer at a time touch a file.
    override suspend fun addText(text: String): Long = database.withTransaction {
        val id = dao.insert(
            ItemRow(isBook = false, title = titleOf(text), usedAt = now(), seconds = secondsFor(text.length)),
        )
        write(id, 0, text)
        id
    }

    override suspend fun setText(id: Long, text: String) = database.withTransaction {
        val row = dao.find(id)
        if (row != null) {
            write(id, 0, text)
            dao.update(row.copy(title = titleOf(text), usedAt = now(), seconds = secondsFor(text.length)))
        }
    }

    override suspend fun addBook(title: String, chapters: List<BookChapter>): Long {
        // Also the removed ones. Read before the transaction, which a flow must not be read in.
        val known = dao.recent().first().map { it.id } + dao.removed()
        return database.withTransaction { reopen(known, title, chapters) ?: insertBook(title, chapters) }
    }

    /** The book of [ids] that has this title and these texts, moved to the top, with its place kept. Null if there is none. */
    private suspend fun reopen(ids: List<Long>, title: String, chapters: List<BookChapter>): Long? {
        val lengths = chapters.map { it.text.length }
        val row = ids.firstNotNullOfOrNull { id ->
            dao.find(id)?.takeIf { row ->
                row.isBook && row.title == title && dao.chapters(id).map { it.characters } == lengths &&
                    chapters.indices.all { text(id, it) == chapters[it].text }
            }
        } ?: return null
        dao.update(row.copy(usedAt = now(), isRemoved = false))
        return row.id
    }

    private suspend fun insertBook(title: String, chapters: List<BookChapter>): Long {
        val seconds = secondsFor(chapters.firstOrNull()?.text?.length ?: 0)
        val id = dao.insert(ItemRow(isBook = true, title = title, usedAt = now(), seconds = seconds))
        chapters.forEachIndexed { number, chapter -> write(id, number, chapter.text) }
        dao.insertChapters(chapters.mapIndexed { number, it -> ChapterRow(id, number, it.title, it.text.length) })
        return id
    }

    override suspend fun chapters(id: Long): List<ChapterInfo> =
        dao.chapters(id).map { ChapterInfo(it.title, it.characters) }

    override suspend fun text(id: Long, chapter: Int): String =
        withContext(Dispatchers.IO) { file(id, chapter).readFully().decodeToString() }

    override suspend fun update(id: Long, change: (Item) -> Item) = database.withTransaction {
        val row = dao.find(id)
        if (row != null) {
            val item = change(row.toItem())
            // A book is as long as its open chapter.
            val opened = if (row.isBook && item.chapter != row.chapter) {
                dao.chapters(id).getOrNull(item.chapter)
            } else {
                null
            }
            dao.update(
                row.copy(
                    usedAt = now(), seconds = opened?.let { secondsFor(it.characters) } ?: item.seconds,
                    chapter = item.chapter, sentence = item.sentence, voice = item.voice, speed = item.speed,
                    toldSpeed = item.toldSpeed,
                ),
            )
        }
    }

    override suspend fun remove(id: Long) = dao.setRemoved(id, true)

    override suspend fun restore(id: Long) = dao.setRemoved(id, false)

    override suspend fun forgetRemoved() {
        val gone = database.withTransaction {
            dao.removed().onEach {
                dao.deleteChapters(it)
                dao.delete(it)
            }
        }
        withContext(Dispatchers.IO) { gone.forEach { File(folder, "$it").deleteRecursively() } }
    }

    private fun file(id: Long, chapter: Int) = AtomicFile(File(folder, "$id/$chapter.txt"))

    private suspend fun write(id: Long, chapter: Int, text: String) = withContext(Dispatchers.IO) {
        File(folder, "$id").mkdirs()
        val file = file(id, chapter)
        val stream = file.startWrite()
        try {
            stream.write(text.encodeToByteArray())
            file.finishWrite(stream)
        } catch (e: IOException) {
            file.failWrite(stream)
            throw e
        }
    }

    private fun titleOf(text: String): String {
        val line = text.replace(Regex("\\s+"), " ").trim()
        if (line.length <= 80) return line
        val space = line.lastIndexOf(' ', 80)
        var cut = line.take(if (space > 0) space else 80)
        // Half of an emoji would show as a broken sign.
        if (cut.last().isHighSurrogate()) cut = cut.dropLast(1)
        return cut.trimEnd(' ', ',', ';', ':') + "…"
    }

    private fun secondsFor(characters: Int) = (characters / 15.0).roundToInt().coerceAtLeast(1)

    private fun ItemRow.toItem() =
        Item(id, isBook, title, usedAt, seconds, chapter, sentence, voice, speed, toldSpeed)
}
