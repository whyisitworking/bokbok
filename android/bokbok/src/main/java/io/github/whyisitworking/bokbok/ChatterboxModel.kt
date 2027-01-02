package io.github.whyisitworking.bokbok

import android.content.Context
import java.io.File
import java.io.IOException

/**
 * The models for [ChatterboxTts]. Minor versions may add some, so a `when` needs an `else`.
 *
 * @property voices The voices of the model, known without its files. In the order of [ChatterboxTts.voices], so the first
 * is the default.
 */
public enum class ChatterboxModel(public val voices: List<BokbokVoice>) {
    /** 494 MB to download. Chatterbox Nano, by Resemble AI, with its own voice. */
    NANO(listOf(BokbokVoice("original", gender = null, accent = null))),

    /**
     * 769 MB to download. Chatterbox Turbo, by Resemble AI, the larger model, with the same voice as [NANO]. Its
     * language part does 3.4 times the work, so it is slower. It has not yet been measured on phones.
     */
    TURBO(listOf(BokbokVoice("original", gender = null, accent = null)));

    /** What the names of its files begin with. */
    internal val fileName get() = "chatterbox_${name.lowercase()}"
}

/**
 * Where the files of a model are.
 *
 * @property path The folder and the name of the model: for `/some/folder/chatterbox_nano`, the files are
 * `chatterbox_nano.ktw` and `chatterbox_nano.cbv` in `/some/folder`. For [ChatterboxModel.TURBO], the name is
 * `chatterbox_turbo`. They must not change while an engine uses them.
 * If they come from a download or from the app's assets, do not store the path: it changes with updates of the app.
 */
public class ChatterboxModelFiles(public val path: File) {
    internal val files = ModelFiles(path, listOf("${path.name}.ktw", "${path.name}.cbv"))
}

/**
 * The model that the app contains, as the assets `chatterbox_nano.ktw` and `chatterbox_nano.cbv` in [folder], or for
 * [ChatterboxModel.TURBO] `chatterbox_turbo.ktw` and `chatterbox_turbo.cbv`. All else is as for a [BokbokModel].
 *
 * @throws BokbokException.ModelMissing With the name of the first file that is not there.
 * @throws BokbokException.Storage If a file cannot be copied, for example because there is not enough free space.
 */
public suspend fun ChatterboxModel.fromAssets(context: Context, folder: String = "bokbok"): ChatterboxModelFiles =
    try {
        ChatterboxModelFiles(copyAssets(context, folder, fileName) { ChatterboxModelFiles(it).files })
    } catch (e: IOException) {
        throw BokbokException.Storage(e.toString(), e)
    }
