package io.github.whyisitworking.bokbok.app.page

import io.github.whyisitworking.bokbok.app.data.ChapterInfo
import io.github.whyisitworking.bokbok.app.data.Item
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.Downloads
import io.github.whyisitworking.bokbok.app.play.PlayerState
import io.github.whyisitworking.bokbok.app.voice.DEFAULT_VOICE
import io.github.whyisitworking.bokbok.app.voice.EngineOptions
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import java.io.File
import kotlinx.coroutines.flow.StateFlow

sealed interface Notice {
    data object LastTextInRecent : Notice
    data object GpuStopped : Notice
    /** Waiting, running or stopped, as [Downloads.states] says. */
    data class Downloading(val download: Download) : Notice
    /** [voice] is the one that was marked in the list, or the first of the model. */
    data class DownloadReady(val voice: Voice) : Notice
}

/** What lies over the page. */
sealed interface Sheet {
    data object Voices : Sheet
    data class Mix(val model: Model) : Sheet
    data object Speed : Sheet
    data object SleepTimer : Sheet
    data object Chapters : Sheet
    data object Save : Sheet
    /** [voice] is marked for [Notice.DownloadReady]. */
    data class MobileData(val downloads: List<Download>, val voice: Voice?) : Sheet
    data class NoSpace(val download: Download, val needed: Long, val free: Long) : Sheet
    data class Damaged(val model: Model, val isMissing: Boolean) : Sheet
    data object OnlyLink : Sheet
    data class NoText(val file: String) : Sheet
    data object LockedBook : Sheet
    data class Unreadable(val file: String) : Sheet
    data class DeleteDownload(val download: Download) : Sheet
    data class DeleteVoice(val voice: Voice) : Sheet
}

/**
 * @property item Null on a new, empty page.
 * @property isEditing The text can be typed in. Otherwise a tap on a sentence jumps there.
 * @property opening The name of a file that is being read.
 * @property tellsSpeed Whether the player shows [PlayerState.madeIn] now.
 */
data class PageState(
    val item: Item? = null, val text: String = "", val isEditing: Boolean = true,
    val chapters: List<ChapterInfo> = emptyList(), val voice: Voice = DEFAULT_VOICE, val speed: Float = 1f,
    val isEnglish: Boolean = true, val notice: Notice? = null, val sheet: Sheet? = null, val opening: String? = null,
    val tellsSpeed: Boolean = false,
)

/** What the page shows and does. All functions are called on the main thread and return at once. */
interface PageModel {
    val state: StateFlow<PageState>
    fun newText()
    fun typed(text: String, cursor: Int)
    /** The pencil. */
    fun edit()
    fun playOrPause()
    fun open(id: Long)
    /** From another app. */
    fun openText(text: String, playsAtOnce: Boolean)
    /** [file] is the app's own copy, and is deleted afterwards. */
    fun openFile(file: File, name: String)
    fun openChapter(chapter: Int)
    fun choose(voice: Voice)
    fun setSpeed(speed: Float)
    fun setOptions(options: EngineOptions)
    /** Asks about mobile data if needed. [voice] is offered when it is ready. */
    fun get(download: Download, voice: Voice? = null)
    fun getAnyway(downloads: List<Download>, voice: Voice?, mobileToo: Boolean)
    fun show(sheet: Sheet?)
    fun closeNotice()
    /** "Undo", "Use it" or "Try again". */
    fun acceptNotice()
    /** The app goes to the background: store everything now. */
    fun store()
}
