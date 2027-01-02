#if DEBUG
extension Board {
    static var settingsScenes: [BoardScene] {
        [
            BoardScene("Settings") {
                $0.downloads.set(.chatterbox, .ready)
                $0.shell.path = [.settings]
            },
            BoardScene("Downloads") {
                $0.hasDownloadsAndVoice()
                $0.shell.path = [.settings, .downloads]
            },
            BoardScene("Advanced") { $0.shell.path = [.settings, .advanced] },
            BoardScene("Report") {
                ReportDraft.ofBoard = ReportDraft(words: "It says “lead” like the metal.")
                // Something was played, so the text can be added.
                $0.parts.page.playOrPause()
                $0.shell.path = [.settings, .report]
            },
            BoardScene("ReportSent") {
                ReportDraft.ofBoard = ReportDraft(sending: .sent)
                $0.shell.path = [.settings, .report]
            },
            BoardScene("About") { $0.shell.path = [.settings, .about] },
            BoardScene("MacSettings") {
                $0.hasDownloadsAndVoice()
                $0.shell.settings = .downloads
            },
        ]
    }

    private func hasDownloadsAndVoice() {
        downloads.set(.chatterbox, .ready)
        // The fake shelf cannot fail.
        try! shelf.add(Voice(.chatterbox, "own-1", "Me", file: "own-1"))
    }
}
#endif
