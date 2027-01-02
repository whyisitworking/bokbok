package io.github.whyisitworking.bokbok.download

/**
 * The commit of the repository on Hugging Face that has the file below. Not the one of a model, as in
 * [CHATTERBOX_REVISION].
 */
internal const val CLONING_REVISION = "76b5da0eb18b4019118d42a4cad1a91e0758d2c9"
internal const val DEFAULT_CLONING_SOURCE = "https://huggingface.co/gareeeb/bokbok/resolve/$CLONING_REVISION/tts/"

/** The file of this release, on a line of its own, so that a script can compare it with other lists. */
internal val RELEASED_CLONING_FILES = mapOf(
    ChatterboxCloning to listOf(
        ModelFile("chatterbox_nano_clone.ktw", 268_290_816, "6ed82141d7dfcbd24820c186eec2f75e630351f757155fecd69a80cc5556b599"),
    ),
)
