package io.github.whyisitworking.bokbok.download

import io.github.whyisitworking.bokbok.BokbokModel

/** The commit of the repository on Hugging Face that has the files below. */
internal const val REVISION = "8cb18b33b15fb17d4943ba6b1e1ab46e2100ef07"
internal const val DEFAULT_SOURCE = "https://huggingface.co/gareeeb/bokbok/resolve/$REVISION/tts/"

private val frontend =
    ModelFile("en_frontend.ktf", 24_652_160, "6531494be33b3129aa4268a2ec0fe75adca10223af69df591a4562f9157ab3b6")

/** The files of this release. Keep each on a line of its own, so that a script can compare them with other lists. */
internal val RELEASED_FILES = mapOf(
    BokbokModel.NANO to listOf(
        ModelFile("nano.ktw", 65_449_024, "1b083d435efea26963fac5d47268d0884ccb86041087e5280be663696a21c62d"),
        ModelFile("nano_en.ktv", 5_222_896, "6a6b697cc80cd8d36c0134b37e32e065cb5cf2749d2df35834a1d07704e5706d"),
        frontend,
    ),
    BokbokModel.PICO to listOf(
        ModelFile("pico.ktw", 28_379_328, "587a8f5f975e2e5ea2a5e734d626735a95a903304a3fd513187817e01ea9c006"),
        ModelFile("pico_en.ktv", 2_089_168, "22fef11eda324a9ad05ffb8213c035613f8e8f03081e627f7909728a840eaeed"),
        frontend,
    ),
    BokbokModel.MINI to listOf(
        ModelFile("mini.ktw", 324_604_544, "6f77a0df06b50b4fe8a9af51fc26c6226c033ab7ba0af1f4ddec6055ad7eb0c1"),
        ModelFile("mini_en.ktv", 5_745_184, "a921b825b855d099451399af8a682f53e2870298bdff5f80b658013cd15e27a3"),
        frontend,
    ),
    BokbokModel.KOKORO to listOf(
        ModelFile("kokoro.ktw", 324_604_736, "09ff7d780c2ada4c4e2ee495937239f2ac268c00b8e16659523b7dd66488b630"),
        ModelFile("kokoro_en.ktv", 14_681_424, "98e7822b8f9b39fd96a39532ad9fb72858a62b93b2cc797228c7d2ff69d02ca0"),
        frontend,
    ),
)
