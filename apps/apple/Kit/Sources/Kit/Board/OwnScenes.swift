#if DEBUG
extension Board {
    static var ownScenes: [BoardScene] {
        let me = Voice(.chatterbox, "own-1", Words.ownDefaultName, file: "own-1.cbv")
        func scene(_ name: String, _ step: OwnStep) -> BoardScene {
            BoardScene(name) { board in
                board.shell.path = [.ownVoice]
                board.parts.own.step.set(step)
            }
        }
        return [
            scene("OwnStart", .start),
            scene("OwnRead", .read(nil)),
            scene("OwnRecording", .recording(seconds: 9)),
            scene("OwnListen", .listen(seconds: 16)),
            scene("OwnMaking", .downloading(received: 300_000_000, total: 762_000_000, held: nil)),
            scene("OwnMaking2", .making(name: me.label)),
            scene("OwnReady", .ready(me)),
            BoardScene("OwnUsed") { board in
                try? board.shelf.add(me)
                board.parts.page.choose(me)
            },
            scene("OwnShort", .read(.tooShort(seconds: 4))),
            BoardScene("OwnMic") { board in
                board.shell.path = [.ownVoice]
                board.parts.own.step.set(.read(nil))
                board.parts.page.show(.microphoneOff)
            },
        ]
    }
}
#endif
