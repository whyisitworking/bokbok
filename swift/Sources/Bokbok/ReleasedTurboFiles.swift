/// The files of Chatterbox Turbo for this release, on Hugging Face. One line for each, which scripts can read. Again a
/// revision of its own, all zeros until the files have been uploaded.
enum ReleasedTurboFiles {
    static let revision = "0000000000000000000000000000000000000000"

    static let files: [ChatterboxModel: [ModelFile]] = [
        .turbo: [
            ModelFile(
                "chatterbox_turbo.ktw", 768_391_808,
                "8d4f35af92d47c00593ec691c1c608c25afba92350ad3a49cc602ac5cb599a3e"),
            ModelFile(
                "chatterbox_turbo.cbv", 165_440,
                "95615fd7ac8709c428289a2e4de051e6495723cec206976bc98ed336b2ccc080"),
        ],
    ]
}
