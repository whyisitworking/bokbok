package io.github.whyisitworking.kittenoxide

/**
 * A voice of a model, from [KittenModel.voices].
 *
 * @property name What [KittenTts.speak], [KittenTts.save] and [KittenTts.stream] take, and [KittenTts.voices] lists.
 * @property gender How the voice sounds, or null if the authors of the model do not say.
 * @property accent The accent of the voice, or null if the authors of the model do not say.
 */
public class KittenVoice internal constructor(
    public val name: String, public val gender: Gender?, public val accent: Accent?,
) {
    /** Minor versions may add some, so a `when` needs an `else`. */
    public enum class Gender { FEMALE, MALE }

    /** Minor versions may add some, so a `when` needs an `else`. */
    public enum class Accent { AMERICAN, BRITISH }

    /** The [name]. */
    override fun toString(): String = name
}

internal fun female(vararg names: String, accent: KittenVoice.Accent? = null) =
    names.map { KittenVoice(it, KittenVoice.Gender.FEMALE, accent) }

internal fun male(vararg names: String, accent: KittenVoice.Accent? = null) =
    names.map { KittenVoice(it, KittenVoice.Gender.MALE, accent) }
