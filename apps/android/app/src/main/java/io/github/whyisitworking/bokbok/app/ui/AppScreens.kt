package io.github.whyisitworking.bokbok.app.ui

import android.Manifest
import android.content.ActivityNotFoundException
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings as AndroidSettings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.listSaver
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.runtime.toMutableStateList
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.navigation3.runtime.NavEntry
import androidx.navigation3.runtime.NavKey
import androidx.navigation3.ui.NavDisplay
import io.github.whyisitworking.bokbok.ChatterboxTts
import io.github.whyisitworking.bokbok.app.BuildConfig
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.Wiring
import io.github.whyisitworking.bokbok.app.copyIn
import io.github.whyisitworking.bokbok.app.data.Item
import io.github.whyisitworking.bokbok.app.downloads.Download
import io.github.whyisitworking.bokbok.app.downloads.DownloadState
import io.github.whyisitworking.bokbok.app.downloads.megabytes
import io.github.whyisitworking.bokbok.app.nameOf
import io.github.whyisitworking.bokbok.app.page.Notice
import io.github.whyisitworking.bokbok.app.page.Sheet
import io.github.whyisitworking.bokbok.app.sendReport
import io.github.whyisitworking.bokbok.app.ui.own.OwnActions
import io.github.whyisitworking.bokbok.app.ui.own.OwnVoiceScreens
import io.github.whyisitworking.bokbok.app.ui.page.PageActions
import io.github.whyisitworking.bokbok.app.ui.page.PageScreen
import io.github.whyisitworking.bokbok.app.ui.recent.RecentScreen
import io.github.whyisitworking.bokbok.app.ui.settings.AboutScreen
import io.github.whyisitworking.bokbok.app.ui.settings.AdvancedScreen
import io.github.whyisitworking.bokbok.app.ui.settings.DownloadsScreen
import io.github.whyisitworking.bokbok.app.ui.settings.ReportScreen
import io.github.whyisitworking.bokbok.app.ui.settings.SettingsActions
import io.github.whyisitworking.bokbok.app.ui.settings.SettingsScreen
import io.github.whyisitworking.bokbok.app.ui.settings.TextScreen
import io.github.whyisitworking.bokbok.app.ui.settings.licencesText
import io.github.whyisitworking.bokbok.app.voice.EngineFault
import io.github.whyisitworking.bokbok.app.voice.RECORDING_RATE
import io.github.whyisitworking.bokbok.app.voice.SAMPLE_RATE
import io.github.whyisitworking.bokbok.app.voice.Voice
import java.io.IOException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

private data object Page : NavKey
private data object Recent : NavKey
private data object Settings : NavKey
private data object Downloads : NavKey
private data object Advanced : NavKey
private data object Report : NavKey
private data object About : NavKey
private data object Licences : NavKey
private data object Privacy : NavKey
private data object OwnVoice : NavKey

private val SCREENS = listOf(Page, Recent, Settings, Downloads, Advanced, Report, About, Licences, Privacy, OwnVoice)

private const val SOURCE = "https://github.com/whyisitworking/bokbok"
private const val NOTICE_MILLIS = 1_000L
private val FILE_TYPES = arrayOf("text/plain", "application/epub+zip", "application/pdf", "application/octet-stream")

private val stackSaver = listSaver<SnapshotStateList<NavKey>, Int>(
    save = { stack -> stack.map(SCREENS::indexOf) },
    restore = { saved -> saved.map<Int, NavKey> { SCREENS[it] }.toMutableStateList() },
)

/** All screens of the app, and the sheets over them. */
@Composable
fun AppScreens(app: Wiring) {
    val context = LocalContext.current
    val stack = rememberSaveable(saver = stackSaver) { listOf<NavKey>(Page).toMutableStateList() }
    fun show(screen: NavKey) {
        if (stack.last() != screen) stack.add(screen)
    }
    fun home() {
        if (stack.size > 1) stack.removeRange(1, stack.size)
    }
    fun back() {
        if (stack.size == 1) return
        if (stack.last() == OwnVoice) {
            app.previews.stop()
            app.ownVoice.leave()
        }
        stack.removeAt(stack.lastIndex)
    }

    val arrived by app.arrived.collectAsStateWithLifecycle()
    LaunchedEffect(arrived) {
        if (!arrived) return@LaunchedEffect
        while (stack.size > 1) back()
        app.arrived.value = false
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) open(app, context.applicationContext, uri)
    }
    val openFile = { picker.launch(FILE_TYPES) }

    NavDisplay(
        backStack = stack,
        onBack = ::back,
        entryProvider = { screen ->
            NavEntry(screen) {
                when (screen) {
                    Page -> MainPage(app, openFile, ::show)
                    Recent -> RecentTexts(app, ::home, ::back)
                    Settings -> SettingsPage(app, ::show, ::back)
                    Downloads -> DownloadsPage(app, ::back)
                    Advanced -> AdvancedPage(app, ::back)
                    Report -> {
                        val page by app.page.state.collectAsStateWithLifecycle()
                        ReportScreen(
                            page.text.takeIf { it == app.playedText },
                            onSend = { sendReport(BuildConfig.REPORT_URL, it, BuildConfig.VERSION_NAME) },
                            onBack = ::back,
                        )
                    }
                    About -> AboutScreen(
                        BuildConfig.VERSION_NAME,
                        onLicences = { show(Licences) },
                        onPrivacy = { show(Privacy) },
                        onSource = { browse(context, SOURCE) },
                        onBack = ::back,
                    )
                    Licences -> TextScreen(
                        stringResource(R.string.licences), remember { licencesText(context) }, ::back,
                    )
                    Privacy -> TextScreen(stringResource(R.string.privacy), stringResource(R.string.privacy_text), ::back)
                    OwnVoice -> OwnVoicePage(app, ::back, ::home)
                }
            }
        },
    )
    AppSheets(app, openFile, showDownloads = { show(Downloads) }, addOwn = { show(OwnVoice) })
}

@Composable
private fun MainPage(app: Wiring, openFile: () -> Unit, show: (NavKey) -> Unit) {
    val context = LocalContext.current
    val page by app.page.state.collectAsStateWithLifecycle()
    val player by app.player.state.collectAsStateWithLifecycle()
    val sentences by app.player.sentences.collectAsStateWithLifecycle()
    val sleep by app.sleep.state.collectAsStateWithLifecycle()
    val downloads by app.downloads.states.collectAsStateWithLifecycle()
    val actions = PageActions(
        newText = app.page::newText,
        recent = { show(Recent) },
        settings = { show(Settings) },
        leaveBook = {
            app.scope.launch {
                val text = app.library.recent.first().firstOrNull { !it.isBook }
                if (text != null) app.page.open(text.id) else app.page.newText()
            }
        },
        chapters = { app.page.show(Sheet.Chapters) },
        paste = { clipboard(context)?.let { app.page.openText(it, false) } },
        openFile = openFile,
        typed = app.page::typed,
        edit = app.page::edit,
        playOrPause = {
            app.previews.stop()
            app.page.playOrPause()
        },
        jumpBy = app.player::jumpBy,
        jumpTo = app.player::jumpTo,
        jumpToFraction = app.player::jumpToFraction,
        voice = { app.page.show(Sheet.Voices) },
        speed = { app.page.show(Sheet.Speed) },
        sleep = { app.page.show(Sheet.SleepTimer) },
        save = { app.page.show(Sheet.Save) },
        closeNotice = app.page::closeNotice,
        acceptNotice = app.page::acceptNotice,
    )
    val download = (page.notice as? Notice.Downloading)?.let { downloads[it.download] }
    PageScreen(page, player, sentences, sleep, download, actions)
}

@Composable
private fun RecentTexts(app: Wiring, home: () -> Unit, back: () -> Unit) {
    val items by app.library.recent.collectAsStateWithLifecycle(emptyList())
    val page by app.page.state.collectAsStateWithLifecycle()
    val player by app.player.state.collectAsStateWithLifecycle()
    var removed by remember { mutableStateOf<Item?>(null) }
    val now = remember { System.currentTimeMillis() }
    DisposableEffect(Unit) {
        onDispose { app.scope.launch { app.library.forgetRemoved() } }
    }
    RecentScreen(
        items,
        playing = page.item?.id.takeIf { player.phase.isRunning },
        removed = removed,
        now = now,
        onOpen = { id ->
            // Opening what is already there would stop it.
            if (id != app.page.state.value.item?.id) app.page.open(id)
            home()
        },
        onRemove = { item ->
            val isOpen = item.id == app.page.state.value.item?.id
            removed = item
            app.scope.launch {
                app.library.remove(item.id)
                if (isOpen) emptyPage(app)
            }
        },
        onUndo = {
            removed?.let { item -> app.scope.launch { app.library.restore(item.id) } }
            removed = null
        },
        onNew = {
            app.page.newText()
            home()
        },
        onBack = back,
    )
}

/** After the open text was removed. "Your last text is in Recent" would not be true then. */
private suspend fun emptyPage(app: Wiring) {
    app.page.newText()
    val told = withTimeoutOrNull(NOTICE_MILLIS) { app.page.state.first { it.notice == Notice.LastTextInRecent } }
    if (told != null) app.page.closeNotice()
}

@Composable
private fun SettingsPage(app: Wiring, show: (NavKey) -> Unit, back: () -> Unit) {
    val states by app.downloads.states.collectAsStateWithLifecycle()
    val onPhone = app.downloads.picoSize +
        Download.entries.filter { states[it] == DownloadState.Ready }.sumOf(app.downloads::size)
    SettingsScreen(
        onPhone,
        SettingsActions(
            downloads = { show(Downloads) },
            advanced = { show(Advanced) },
            report = { show(Report) },
            about = { show(About) },
            back = back,
        ),
    )
}

@Composable
private fun DownloadsPage(app: Wiring, back: () -> Unit) {
    val states by app.downloads.states.collectAsStateWithLifecycle()
    val shelf by app.shelf.voices.collectAsStateWithLifecycle()
    DownloadsScreen(
        states, app.downloads::size, app.downloads.picoSize, shelf,
        onGet = { app.page.get(it) },
        onCancel = app.downloads::cancel,
        onDelete = { app.page.show(Sheet.DeleteDownload(it)) },
        onDeleteVoice = { app.page.show(Sheet.DeleteVoice(it)) },
        onBack = back,
    )
}

@Composable
private fun AdvancedPage(app: Wiring, back: () -> Unit) {
    val choices by app.preferences.choices.collectAsStateWithLifecycle()
    AdvancedScreen(
        choices.options, showsGpu = !choices.gpuRefused, showsChatterbox = ChatterboxTts.isSupported,
        onChange = app.page::setOptions, onBack = back,
    )
}

@Composable
private fun OwnVoicePage(app: Wiring, back: () -> Unit, home: () -> Unit) {
    val context = LocalContext.current
    val maker = app.ownVoice
    val step by maker.step.collectAsStateWithLifecycle()
    val states by app.downloads.states.collectAsStateWithLifecycle()
    val hearing by app.previews.playing.collectAsStateWithLifecycle()
    var isRefused by rememberSaveable { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    var speaking by remember { mutableStateOf<Job?>(null) }
    val microphone = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        isRefused = !it
        if (it) maker.record()
    }
    val stopHearing = {
        speaking?.cancel()
        app.previews.stop()
    }
    val get = {
        // What is on its way already is left alone: starting it again would ask again about mobile data.
        val wanted = maker.missing.filter {
            val state = app.downloads.states.value[it]
            state != DownloadState.WaitingForWifi && state != DownloadState.Waiting && state !is DownloadState.Running
        }
        if (wanted.isNotEmpty()) {
            if (app.downloads.isOnWifi()) {
                app.page.getAnyway(wanted, null, false)
            } else {
                app.page.show(Sheet.MobileData(wanted, null))
            }
        }
    }
    val actions = OwnActions(
        start = {
            stopHearing()
            maker.start()
            get()
        },
        record = {
            stopHearing()
            app.player.pause()
            val permission = Manifest.permission.RECORD_AUDIO
            if (context.checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED) {
                isRefused = false
                maker.record()
            } else {
                microphone.launch(permission)
            }
        },
        stop = maker::stop,
        hearRecording = { maker.recording?.let { app.previews.hear("recording", it, RECORDING_RATE) } },
        make = {
            stopHearing()
            maker.make(it)
        },
        hearVoice = { voice ->
            stopHearing()
            app.player.pause()
            val sentence = context.getString(R.string.own_test_sentence)
            speaking = scope.launch { speak(app, voice, sentence) }
        },
        stopHearing = stopHearing,
        use = { voice ->
            stopHearing()
            maker.leave()
            app.page.choose(voice)
            home()
        },
        back = back,
        openAndroidSettings = {
            val address = Uri.fromParts("package", context.packageName, null)
            context.startActivity(Intent(AndroidSettings.ACTION_APPLICATION_DETAILS_SETTINGS, address))
        },
        get = get,
    )
    // Read again when a download changes.
    val missing = remember(states) { maker.missing }
    OwnVoiceScreens(step, megabytes(missing.sumOf(app.downloads::size)), hearing, isRefused, actions)
}

/** A sentence in the new voice: the samples inside the app are of the other voices. */
private suspend fun speak(app: Wiring, voice: Voice, sentence: String) {
    try {
        val samples = withContext(Dispatchers.Default) {
            val engine = app.engines.get(voice, app.preferences.choices.value.options)
            val pieces = engine.stream(sentence, voice, 1f).toList()
            val all = FloatArray(pieces.sumOf { it.samples.size })
            var at = 0
            pieces.forEach {
                it.samples.copyInto(all, at)
                at += it.samples.size
            }
            all
        }
        app.previews.hear(voice.key, samples, SAMPLE_RATE)
    } catch (_: EngineFault) {
        // It is just not heard.
    }
}

private fun open(app: Wiring, context: Context, uri: Uri) {
    app.scope.launch {
        try {
            val (file, name) = copyIn(context, uri)
            app.page.openFile(file, name)
        } catch (_: IOException) {
            app.page.show(Sheet.Unreadable(nameOf(context, uri)))
        }
    }
}

private fun clipboard(context: Context): String? = context.getSystemService(ClipboardManager::class.java)
    .primaryClip?.takeIf { it.itemCount > 0 }?.getItemAt(0)?.coerceToText(context)?.toString()

private fun browse(context: Context, address: String) {
    try {
        context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(address)))
    } catch (_: ActivityNotFoundException) {
        // No browser on this phone.
    }
}
