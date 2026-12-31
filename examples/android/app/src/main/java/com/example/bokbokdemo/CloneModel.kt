package com.example.bokbokdemo

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import io.github.whyisitworking.bokbok.BokbokException
import io.github.whyisitworking.bokbok.download.ChatterboxCloning
import io.github.whyisitworking.bokbok.download.DownloadProgress
import io.github.whyisitworking.bokbok.makeVoice
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

/** Records the user, and makes a voice of it. The recording is in memory only, until there is a voice. */
class CloneModel(private val app: Application) : AndroidViewModel(app) {
    /** Whether the screen is there. */
    var isOpen by mutableStateOf(false)
        private set
    var error by mutableStateOf<String?>(null)
        private set

    /** Of the file that makes voices. */
    var isDownloaded by mutableStateOf(false)
        private set
    var isDownloading by mutableStateOf(false)
        private set
    var progress by mutableStateOf<DownloadProgress?>(null)
        private set
    val downloadSize get() = ChatterboxCloning.downloadSize

    var isRecording by mutableStateOf(false)
        private set
    var seconds by mutableFloatStateOf(0f)
        private set

    /** How loud it is now, from 0 to 1. */
    var level by mutableFloatStateOf(0f)
        private set
    private var recording by mutableStateOf<FloatArray?>(null)
    val hasRecording get() = recording != null
    var isPlaying by mutableStateOf(false)
        private set

    var name by mutableStateOf("")
    var isMaking by mutableStateOf(false)
        private set

    private val recorder = VoiceRecorder()
    private var download: Job? = null
    private var sound: Job? = null

    fun open() {
        isDownloaded = ChatterboxCloning.isDownloaded(app)
        error = null
        isOpen = true
    }

    /** Not while it makes a voice, which takes a few seconds and cannot be interrupted. */
    fun close() {
        if (isMaking) return
        download?.cancel() // what has arrived is kept
        sound?.cancel()
        recording = null
        name = ""
        isOpen = false
    }

    fun download() {
        if (isDownloading) return
        isDownloading = true
        error = null
        progress = null
        download = viewModelScope.launch {
            try {
                ChatterboxCloning.download(app) { progress = it }
            } catch (e: BokbokException) {
                error = e.message
            } finally {
                isDownloaded = ChatterboxCloning.isDownloaded(app)
                isDownloading = false
            }
        }
    }

    fun cancelDownload() {
        download?.cancel()
    }

    /** The app may use the microphone. An earlier recording is replaced. */
    fun record() {
        if (isRecording || isMaking) return
        val before = sound.also { it?.cancel() }
        recording = null
        error = null
        seconds = 0f
        level = 0f
        isRecording = true
        recorder.prepare()
        sound = viewModelScope.launch {
            try {
                before?.join() // it may still be playing
                val samples = recorder.record { now, loudness ->
                    seconds = now
                    level = loudness
                }
                if (samples.size > MIN_SECONDS * VoiceRecorder.SAMPLE_RATE) {
                    recording = samples
                } else {
                    error = "That was too short. Read the whole text: it takes about 15 seconds."
                }
            } catch (e: VoiceRecorder.Failure) {
                error = e.message
            } finally {
                isRecording = false
            }
        }
    }

    /** Also when the app goes to the background, where it may not record. */
    fun stopRecording() {
        recorder.stop()
    }

    fun microphoneRefused() {
        error = "Without the microphone, there is no recording. If Android does not ask again, allow it in the " +
            "permissions of this app, in the system's settings."
    }

    fun listen() {
        val recording = recording ?: return
        if (isPlaying) return
        isPlaying = true
        sound = viewModelScope.launch {
            try {
                play(recording)
            } finally {
                isPlaying = false
            }
        }
    }

    fun stopListening() {
        sound?.cancel()
    }

    fun canMakeVoice(speech: SpeechModel) =
        speech.isReady && isDownloaded && hasRecording && !isRecording && !isMaking && name.isNotBlank()

    /** Makes the voice and chooses it. The recording is then gone, and so is the screen. */
    fun makeVoice(speech: SpeechModel) {
        val recording = recording
        if (recording == null || !canMakeVoice(speech)) return
        val name = name.trim()
        error = when {
            speech.hasVoice(name) -> "There is a voice with this name already."
            name.toByteArray().size > MAX_NAME -> "This name is too long."
            else -> null
        }
        if (error != null) return
        stopListening()
        isMaking = true
        viewModelScope.launch {
            var isMade = false
            try {
                val files = ChatterboxCloning.download(app) // returns at once, since the file is there
                val voice = speech.voiceFile(name)
                files.makeVoice(recording, VoiceRecorder.SAMPLE_RATE, name, voice)
                speech.addVoice(name, voice)
                isMade = true
            } catch (e: BokbokException.ModelDamaged) {
                error = "${e.message} Download it again."
                try {
                    ChatterboxCloning.deleteDownload(app)
                } catch (_: BokbokException.Storage) {
                    // Then the next try ends here again.
                }
            } catch (e: BokbokException) {
                error = e.message
            } finally {
                isDownloaded = ChatterboxCloning.isDownloaded(app)
                isMaking = false
            }
            if (isMade) close()
        }
    }

    private companion object {
        /** The library needs more than this. */
        const val MIN_SECONDS = 5

        /** In bytes, as the library allows. */
        const val MAX_NAME = 64
    }
}
