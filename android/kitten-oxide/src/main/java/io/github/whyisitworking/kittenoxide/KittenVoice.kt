package io.github.whyisitworking.kittenoxide

import java.util.Objects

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

    override fun equals(other: Any?): Boolean =
        other is KittenVoice && name == other.name && gender == other.gender && accent == other.accent

    override fun hashCode(): Int = Objects.hash(name, gender, accent)

    /** The [name]. */
    override fun toString(): String = name
}

internal fun female(vararg names: String, accent: KittenVoice.Accent? = null) =
    names.map { KittenVoice(it, KittenVoice.Gender.FEMALE, accent) }

internal fun male(vararg names: String, accent: KittenVoice.Accent? = null) =
    names.map { KittenVoice(it, KittenVoice.Gender.MALE, accent) }
