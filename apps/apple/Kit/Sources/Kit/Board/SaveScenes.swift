#if DEBUG
import Foundation

extension Board {
    static var saveScenes: [BoardScene] {
        func scene(_ name: String, _ prepare: @escaping (Board) -> Void) -> BoardScene {
            BoardScene(name) { board in
                prepare(board)
                board.parts.page.show(.save)
            }
        }
        let saved = SavedFiles(
            name: "Welcome back to the channel", audio: URL(filePath: "/Bokbok/Welcome back to the channel.m4a"),
            captions: URL(filePath: "/Bokbok/Welcome back to the channel.srt"))
        return [
            scene("Save") { $0.preferences.change { $0.captions = true } },
            scene("Saving") { $0.parts.saver.state.set(.making(made: 128, total: 180)) },
            scene("Saved") { $0.parts.saver.state.set(.done(saved, m4a: true, seconds: 180)) },
            scene("SaveBook") {
                $0.openAlice()
                $0.playing("sister", total: 720)
            },
            scene("SaveFailed") { $0.parts.saver.state.set(.full(made: 128, total: 180)) },
        ]
    }
}
#endif
