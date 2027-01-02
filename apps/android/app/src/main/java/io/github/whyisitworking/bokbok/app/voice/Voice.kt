package io.github.whyisitworking.bokbok.app.voice

enum class EngineName(val label: String) { KITTEN("Kitten"), KOKORO("Kokoro"), CHATTERBOX("Chatterbox") }

/** The names are stored with texts and voices, so they never change. */
enum class Model(val engine: EngineName, val title: String, val size: String) {
    PICO(EngineName.KITTEN, "Kitten Pico", "Pico"),
    NANO(EngineName.KITTEN, "Kitten Nano", "Nano"),
    MINI(EngineName.KITTEN, "Kitten Mini", "Mini"),
    KOKORO(EngineName.KOKORO, "Kokoro", "Kokoro"),
    /** Chatterbox Nano, from before there was Turbo. */
    CHATTERBOX(EngineName.CHATTERBOX, "Chatterbox Nano", "Nano"),
    TURBO(EngineName.CHATTERBOX, "Chatterbox Turbo", "Turbo");

    val hasSpeed get() = engine != EngineName.CHATTERBOX
    val canMix get() = engine != EngineName.CHATTERBOX
}

/**
 * @property name What the library calls it: "otis", a mix such as "otis:70+eleanor:30", or "own-1767225600000".
 * @property label What the person calls it.
 * @property file The file of the person's own voice, in the folder of the [VoiceShelf]. Null for all others.
 *
 * The shelf has each own voice once, with [Model.CHATTERBOX]. Turbo speaks with the same file, see [ownVoices].
 */
data class Voice(val model: Model, val name: String, val label: String, val file: String? = null) {
    /** For storing. */
    val key get() = "${model.name}/$name"
    val isOwn get() = file != null
    val isMix get() = '+' in name
    /** An own voice is the same with Nano and with Turbo. */
    fun isSameAs(other: Voice) = name == other.name && (isOwn || model == other.model)
    /** In "… is ready", after its download: both models of Chatterbox call their own voice the same. */
    val readyName get() = if (model.engine == EngineName.CHATTERBOX && !isOwn) model.title else label
    /** On the voice button. */
    val title get() = "$label · ${model.engine.label}"
}
