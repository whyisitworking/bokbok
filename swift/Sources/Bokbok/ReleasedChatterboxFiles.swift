/// The files of Chatterbox Nano for this release, on Hugging Face. One line for each, which scripts can read. The
/// revision is not the one of the other models: theirs would count as missing after an update of the app if it changed.
enum ReleasedChatterboxFiles {
    static let revision = "edd0471bbb6f4c502b8f03ea60d6f427ff82d2ba"

    static let files: [ChatterboxModel: [ModelFile]] = [
        .nano: [
            ModelFile(
                "chatterbox_nano.ktw", 494_047_232, "636290b2748b366b3de4cbc0cd107a868661606ba9610c312ea4fdecd1c42ed4"),
            ModelFile("chatterbox_nano.cbv", 165_440, "199700adf24470fd341717834771dfed05ccc4e38a0ab1b649b6bfdacfbd11f4"),
        ],
    ]
}
