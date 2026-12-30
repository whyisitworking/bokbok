package io.github.whyisitworking.bokbok.download

import io.github.whyisitworking.bokbok.ChatterboxModel

/**
 * The commit of the repository on Hugging Face that has the files below. Not the one of the other models: theirs would
 * count as missing after an update of the app if it changed.
 */
internal const val CHATTERBOX_REVISION = "edd0471bbb6f4c502b8f03ea60d6f427ff82d2ba"
internal const val DEFAULT_CHATTERBOX_SOURCE = "https://huggingface.co/gareeeb/bokbok/resolve/$CHATTERBOX_REVISION/tts/"

/** The files of this release. Keep each on a line of its own, so that a script can compare them with other lists. */
internal val RELEASED_CHATTERBOX_FILES = mapOf(
    ChatterboxModel.NANO to listOf(
        ModelFile("chatterbox_nano.ktw", 494_047_232, "636290b2748b366b3de4cbc0cd107a868661606ba9610c312ea4fdecd1c42ed4"),
        ModelFile("chatterbox_nano.cbv", 165_440, "199700adf24470fd341717834771dfed05ccc4e38a0ab1b649b6bfdacfbd11f4"),
    ),
)
