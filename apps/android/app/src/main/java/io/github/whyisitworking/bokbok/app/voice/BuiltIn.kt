package io.github.whyisitworking.bokbok.app.voice

import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.ChatterboxModel

/** The voices that come with a model, known without its files. The first is the default. */
fun builtInVoices(model: Model): List<Voice> = when (model) {
    Model.PICO -> BokbokModel.PICO.voices
    Model.NANO -> BokbokModel.NANO.voices
    Model.MINI -> BokbokModel.MINI.voices
    Model.KOKORO -> BokbokModel.KOKORO.voices
    Model.CHATTERBOX -> return listOf(Voice(model, ChatterboxModel.NANO.voices.first().name, "Chatterbox"))
    Model.TURBO -> return listOf(Voice(model, ChatterboxModel.TURBO.voices.first().name, "Chatterbox"))
}.sortedByDescending { it.name == "otis" } // Otis is first in the Kitten lists; the rest stay as they are.
    .map { Voice(model, it.name, it.name.substringAfter('_').replaceFirstChar(Char::uppercase)) }

/** Kokoro's names begin with b for the British ones. */
val Voice.isBritish get() = model == Model.KOKORO && name.startsWith("b")

val DEFAULT_VOICE = Voice(Model.PICO, "otis", "Otis")

/** The person's own voices, for Nano or Turbo. Empty for the other models. */
fun ownVoices(model: Model, shelf: List<Voice>): List<Voice> =
    if (model.engine == EngineName.CHATTERBOX) shelf.filter { it.isOwn }.map { it.copy(model = model) } else emptyList()

/** The voice of a stored [key]. The default one if it has been deleted meanwhile. */
fun findVoice(key: String?, shelf: List<Voice>): Voice =
    (Model.entries.flatMap(::builtInVoices) + shelf + ownVoices(Model.TURBO, shelf)).find { it.key == key } ?: DEFAULT_VOICE
