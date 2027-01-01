package io.github.whyisitworking.bokbok.app.voice

enum class EngineName(val label: String) { KITTEN("Kitten"), KOKORO("Kokoro"), CHATTERBOX("Chatterbox") }

/** The names are stored with texts and voices, so they never change. */
enum class Model(val engine: EngineName, val title: String, val size: String) {
    PICO(EngineName.KITTEN, "Kitten Pico", "Pico"),
    NANO(EngineName.KITTEN, "Kitten Nano", "Nano"),
    MINI(EngineName.KITTEN, "Kitten Mini", "Mini"),
    KOKORO(EngineName.KOKORO, "Kokoro", "Kokoro"),
    CHATTERBOX(EngineName.CHATTERBOX, "Chatterbox", "Chatterbox");

    val hasSpeed get() = this != CHATTERBOX
    val canMix get() = this != CHATTERBOX
}

/**
 * @property name What the library calls it: "otis", a mix such as "otis:70+eleanor:30", or "own-1767225600000".
 * @property label What the person calls it.
 * @property file The file of the person's own voice, in the folder of the [VoiceShelf]. Null for all others.
 */
data class Voice(val model: Model, val name: String, val label: String, val file: String? = null) {
    /** For storing. */
    val key get() = "${model.name}/$name"
    val isOwn get() = file != null
    val isMix get() = '+' in name
    /** On the voice button. */
    val title get() = "$label · ${model.engine.label}"
}
