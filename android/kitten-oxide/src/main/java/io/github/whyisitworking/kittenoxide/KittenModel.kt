package io.github.whyisitworking.kittenoxide

import java.io.File

/** The models there are. Both speak English. */
public enum class KittenModel {
    /** The better sound. */
    NANO,

    /** The smaller and faster one. */
    PICO,
}

/**
 * Where the files of a model are.
 *
 * @property path The folder and the name of the model: for `/some/folder/nano`, the files are `nano.ktw`, `nano_en.ktv`
 * and `en_frontend.ktf` in `/some/folder`. They must not change while an engine uses them.
 */
public class KittenModelFiles(public val path: File) {
    private val names = listOf("${path.name}.ktw", "${path.name}_en.ktv", "en_frontend.ktf")

    /** Throws [KittenException.ModelMissing] for the first file that is not there. */
    internal fun check() {
        names.firstOrNull { !path.resolveSibling(it).exists() }?.let { throw KittenException.ModelMissing(it) }
    }

    /** The library's message about a file, from its name on. The whole path fills the screen of a phone. */
    internal fun withoutFolder(message: String): String {
        val start = names.map { message.lastIndexOf("$it: ") }.firstOrNull { it >= 0 } ?: 0
        return message.substring(start)
    }
}
