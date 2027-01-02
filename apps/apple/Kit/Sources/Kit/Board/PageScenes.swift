#if DEBUG
extension Board {
    static var pageScenes: [BoardScene] {
        [
            BoardScene("Main") { $0.ready(total: 7) },
            BoardScene("Preparing") { board in
                board.parts.page.state.change { $0.isEditing = false }
                board.player.state.change { ($0.phase, $0.total) = (.gettingReady, 7) }
            },
            // The sample of the first start names the device.
            BoardScene("Playing") { $0.playing(Words.device == "Mac" ? "Mac," : "phone,", total: 7) },
            BoardScene("Done") { board in
                board.parts.page.state.change { $0.tellsSpeed = true }
                board.player.state.change {
                    $0.phase = .finished
                    ($0.played, $0.total, $0.fraction) = (7, 7, 1)
                    $0.madeIn = MadeIn(speech: 7, computing: 0.2)
                }
            },
            BoardScene("Empty") { $0.parts.page.newText() },
            BoardScene("Typing") { board in
                let typed = "Welcome back to the channel. Today we are fixing a bike"
                board.parts.page.typed(typed, cursor: typed.utf16.count)
                board.ready(total: 4)
            },
            BoardScene("Script") { $0.ready(total: 8) },
            BoardScene("Paused") { $0.playing("fixing", phase: .paused) },
            BoardScene("NotEnglish") { board in
                board.open("Bienvenue sur la chaîne. Aujourd’hui, nous réparons un vélo.")
                board.ready(total: 4)
            },
            BoardScene("Waiting") { $0.download(.waitingForWifi) },
            BoardScene("Downloading") { $0.download(.running(received: 142_000_000, total: 364_000_000)) },
            BoardScene("DownloadReady") { board in
                board.ready(total: 8)
                board.parts.page.state.change { $0.notice = .downloadReady(heart) }
            },
            BoardScene("VoiceSwitched") { board in
                board.parts.page.choose(heart)
                board.ready(total: 8)
            },
            BoardScene("DownloadStopped") { $0.download(.stopped(received: 142_000_000, total: 364_000_000)) },
            BoardScene("Received") { board in
                board.open("Spin the wheel and watch the gap at the brake. Where the rim moves to one side, loosen the spoke on that side by a quarter turn.")
                board.playing("wheel", played: 1, total: 9)
            },
            BoardScene("Book") { $0.book(.ready, at: "Down", played: 0) },
            BoardScene("BookPlaying") { $0.book(.playing, at: "sister", played: 42) },
            BoardScene("BookTimer") { board in
                board.book(.playing, at: "sister", played: 42)
                board.sleep.set(.minutes(24))
            },
            BoardScene("BookBack") { $0.book(.paused, at: "Once", played: 62) },
            BoardScene("Call") { board in
                board.playing("fixing", phase: .paused)
                board.player.state.change { $0.cause = .otherSound }
            },
        ]
    }

    private static let heart = Voice(.kokoro, "heart", "Heart")

    private func ready(total: Double) {
        player.state.change { $0.total = total }
    }
    /// Another text than the one that the board began with.
    private func open(_ text: String) {
        parts.page.openText(text, playsAtOnce: false)
        parts.page.closeNotice()
    }
    private func download(_ state: DownloadState) {
        ready(total: 8)
        downloads.set(.kokoro, state)
    }
    private func book(_ phase: Phase, at word: String, played: Double) {
        openAlice()
        parts.page.set(speed: 1.2)
        if phase == .ready {
            // Nothing is marked yet on the board's picture of a book that was just opened.
            player.state.change { ($0.phase, $0.sentence, $0.total) = (.ready, -1, 722) }
        } else {
            playing(word, phase: phase, played: played, total: 722)
        }
    }
}
#endif
