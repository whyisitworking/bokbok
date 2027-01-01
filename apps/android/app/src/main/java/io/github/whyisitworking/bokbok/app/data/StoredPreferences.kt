package io.github.whyisitworking.bokbok.app.data

import android.content.Context
import androidx.datastore.core.handlers.ReplaceFileCorruptionHandler
import androidx.datastore.preferences.core.MutablePreferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.emptyPreferences
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.longPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import io.github.whyisitworking.bokbok.app.voice.EngineOptions
import io.github.whyisitworking.bokbok.app.voice.Method
import java.io.IOException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.dropWhile
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import androidx.datastore.preferences.core.Preferences as Stored

// One store for the whole process: DataStore refuses a second one on the same file.
private val Context.choicesStore by preferencesDataStore(
    "choices", corruptionHandler = ReplaceFileCorruptionHandler { emptyPreferences() },
)

private val VOICE = stringPreferencesKey("voice")
private val SPEED = floatPreferencesKey("speed")
private val GPU = booleanPreferencesKey("gpu")
private val FAST = booleanPreferencesKey("fast")
private val METHOD = stringPreferencesKey("method")
private val WATERMARK = booleanPreferencesKey("watermark")
private val GPU_SEEN = booleanPreferencesKey("gpuSeen")
private val GPU_REFUSED = booleanPreferencesKey("gpuRefused")
private val M4A = booleanPreferencesKey("m4a")
private val CAPTIONS = booleanPreferencesKey("captions")
private val OPEN_ITEM = longPreferencesKey("openItem")

class StoredPreferences(context: Context, scope: CoroutineScope) : Preferences {
    private val store = context.applicationContext.choicesStore
    private val current = MutableStateFlow(
        runBlocking { store.data.catch { if (it is IOException) emit(emptyPreferences()) else throw it }.first() }
            .toChoices(),
    )
    override val choices: StateFlow<Choices> = current.asStateFlow()

    init {
        val read = current.value
        scope.launch {
            // One writer that always takes the newest, so an older value never lands last.
            current.dropWhile { it === read }.collect { choices ->
                try {
                    store.edit { it.put(choices) }
                } catch (_: IOException) {
                    // A full disk: the choice holds until the app is closed, and the next change tries again.
                }
            }
        }
    }

    override fun change(edit: (Choices) -> Choices) = current.update(edit)
}

// A value of the wrong type would fail only where it is used, so the type is checked here.
private inline fun <reified T> Map<Stored.Key<*>, Any>.read(key: Stored.Key<T>): T? = this[key] as? T

private fun Stored.toChoices(): Choices {
    val all = asMap()
    val d = Choices()
    val o = EngineOptions()
    return Choices(
        voice = all.read(VOICE) ?: d.voice,
        speed = all.read(SPEED)?.takeIf { it > 0f && it.isFinite() } ?: d.speed,
        options = EngineOptions(
            gpu = all.read(GPU) ?: o.gpu,
            fast = all.read(FAST) ?: o.fast,
            method = Method.entries.find { it.name == all.read(METHOD) } ?: o.method,
            watermark = all.read(WATERMARK) ?: o.watermark,
        ),
        gpuSeen = all.read(GPU_SEEN) ?: d.gpuSeen,
        gpuRefused = all.read(GPU_REFUSED) ?: d.gpuRefused,
        m4a = all.read(M4A) ?: d.m4a,
        captions = all.read(CAPTIONS) ?: d.captions,
        openItem = all.read(OPEN_ITEM),
    )
}

private fun MutablePreferences.put(choices: Choices) {
    this[VOICE] = choices.voice
    this[SPEED] = choices.speed
    this[GPU] = choices.options.gpu
    this[FAST] = choices.options.fast
    this[METHOD] = choices.options.method.name
    this[WATERMARK] = choices.options.watermark
    this[GPU_SEEN] = choices.gpuSeen
    this[GPU_REFUSED] = choices.gpuRefused
    this[M4A] = choices.m4a
    this[CAPTIONS] = choices.captions
    val open = choices.openItem
    if (open == null) remove(OPEN_ITEM) else this[OPEN_ITEM] = open
}
