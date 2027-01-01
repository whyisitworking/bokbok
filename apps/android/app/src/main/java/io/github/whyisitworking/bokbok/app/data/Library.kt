package io.github.whyisitworking.bokbok.app.data

import io.github.whyisitworking.bokbok.app.books.BookChapter
import io.github.whyisitworking.bokbok.app.voice.Voice
import java.io.File
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow

/**
 * A text or a book, as Recent shows it.
 *
 * @property title The title of a book, or the first 80 characters of a text, in one line.
 * @property seconds How long it is, estimated. For a book, the open chapter.
 * @property voice A [Voice.key]. Only for books, as [speed]; null means the one that is chosen now.
 * @property toldSpeed Whether the player has said how fast it was.
 */
data class Item(
    val id: Long, val isBook: Boolean, val title: String, val usedAt: Long, val seconds: Int = 0, val chapter: Int = 0,
    val sentence: Int = 0, val voice: String? = null, val speed: Float? = null, val toldSpeed: Boolean = false,
)

class ChapterInfo(val title: String, val characters: Int)

/** All texts and books. */
interface Library {
    /** Newest first. Without removed ones. */
    val recent: Flow<List<Item>>
    suspend fun find(id: Long): Item?
    suspend fun addText(text: String): Long
    suspend fun setText(id: Long, text: String)
    suspend fun addBook(title: String, chapters: List<BookChapter>): Long
    /** For a book. Empty for a text. */
    suspend fun chapters(id: Long): List<ChapterInfo>
    /** A text is chapter 0. */
    suspend fun text(id: Long, chapter: Int = 0): String
    /** Changes the stored item. Do not change `id`, `isBook` or `title`. */
    suspend fun update(id: Long, change: (Item) -> Item)
    suspend fun remove(id: Long)
    suspend fun restore(id: Long)
    /** Deletes for good what was removed. */
    suspend fun forgetRemoved()
}

/** Mixes and the person's own voices. */
interface VoiceShelf {
    val voices: StateFlow<List<Voice>>
    /** Where the files of own voices are: private, and never in a backup. */
    val folder: File
    suspend fun add(voice: Voice)
    /** Also deletes the file. */
    suspend fun delete(voice: Voice)
}
