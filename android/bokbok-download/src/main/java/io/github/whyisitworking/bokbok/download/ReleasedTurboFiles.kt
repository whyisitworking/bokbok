package io.github.whyisitworking.bokbok.download

import io.github.whyisitworking.bokbok.ChatterboxModel

/**
 * The commit of the repository on Hugging Face that has the files below. Again one of its own: those of Chatterbox Nano
 * would count as missing after an update of the app if it changed. All zeros until the files have been uploaded.
 */
internal const val TURBO_REVISION = "0000000000000000000000000000000000000000"
internal const val DEFAULT_TURBO_SOURCE = "https://huggingface.co/gareeeb/bokbok/resolve/$TURBO_REVISION/tts/"

/** The files of this release. Keep each on a line of its own, so that a script can compare them with other lists. */
internal val RELEASED_TURBO_FILES = mapOf(
    ChatterboxModel.TURBO to listOf(
        ModelFile("chatterbox_turbo.ktw", 768_391_808, "8d4f35af92d47c00593ec691c1c608c25afba92350ad3a49cc602ac5cb599a3e"),
        ModelFile("chatterbox_turbo.cbv", 165_440, "95615fd7ac8709c428289a2e4de051e6495723cec206976bc98ed336b2ccc080"),
    ),
)
