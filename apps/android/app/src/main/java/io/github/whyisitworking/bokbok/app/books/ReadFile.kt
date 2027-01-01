package io.github.whyisitworking.bokbok.app.books

import java.io.File

class BookChapter(val title: String, val text: String)

sealed interface ReadFile {
    class Text(val text: String) : ReadFile
    class Book(val title: String, val chapters: List<BookChapter>) : ReadFile
    /** Only pictures of pages. */
    data object NoText : ReadFile
    /** Protected by its shop, or with a password. */
    data object Locked : ReadFile
    data object Unreadable : ReadFile
}

interface FileReader {
    /** @param name The file's own name, such as "Alice.epub". */
    suspend fun read(file: File, name: String): ReadFile
}
