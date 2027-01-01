package io.github.whyisitworking.bokbok.app.data

import android.content.Context
import io.github.whyisitworking.bokbok.app.voice.Model
import io.github.whyisitworking.bokbok.app.voice.Voice
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

class StoredShelf(context: Context, database: BokbokDatabase, scope: CoroutineScope) : VoiceShelf {
    override val folder = File(context.noBackupFilesDir, "voices").apply { mkdirs() }
    private val dao = database.voices()
    private val shelf = MutableStateFlow<List<Voice>>(emptyList())
    override val voices: StateFlow<List<Voice>> = shelf.asStateFlow()
    private val mutex = Mutex()

    init {
        scope.launch {
            mutex.withLock {
                // A backup brings the row of an own voice, but not its file.
                withContext(Dispatchers.IO) {
                    dao.all().filter { it.file != null && !File(folder, it.file).exists() }
                        .forEach { dao.delete(it.model, it.name) }
                }
                read()
            }
        }
    }

    override suspend fun add(voice: Voice) = mutex.withLock {
        dao.insert(VoiceRow(voice.model.name, voice.name, voice.label, voice.file, System.currentTimeMillis()))
        read()
    }

    override suspend fun delete(voice: Voice) = mutex.withLock {
        dao.delete(voice.model.name, voice.name)
        voice.file?.let { withContext(Dispatchers.IO) { File(folder, it).delete() } }
        read()
    }

    private suspend fun read() {
        shelf.value = dao.all().map { Voice(Model.valueOf(it.model), it.name, it.label, it.file) }
    }
}
