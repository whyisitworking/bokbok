#if DEBUG
import Foundation

extension Board {
    /// The Mac window of the board, with the four items of its sidebar. MacSettings is among the settings.
    static var macScenes: [BoardScene] {
        func scene(_ name: String, _ prepare: @escaping (Board) -> Void) -> BoardScene {
            BoardScene(name) { board in
                board.fillSidebar()
                prepare(board)
            }
        }
        return [
            scene("MacPlaying") { $0.playing("fixing") },
            scene("MacEmpty") { board in
                board.parts.page.newText()
                board.parts.page.closeNotice()
            },
            scene("MacBook") { board in
                board.parts.page.open(board.library.items.first(where: \.isBook)!.id)
                board.parts.page.set(speed: 1.2)
                board.playing("sister", played: 42, total: 722)
                board.sleep.set(.minutes(24))
                // Setting the speed has moved the book: back to its place in the sidebar.
                let i = board.library.items.firstIndex(where: \.isBook)!
                board.library.items[i].usedAt = Date() - 1
                board.library.restore(board.library.items[i].id)
            },
            scene("MacVoice") { board in
                board.playing("fixing")
                board.parts.page.show(.voices)
            },
            scene("MacSave") { board in
                board.playing("fixing")
                board.preferences.change { $0.captions = true }
                board.parts.page.show(.save)
            },
        ]
    }

    /// Below the welcome text that is open: a book, a text of today and one of yesterday.
    private func fillSidebar() {
        let welcome = library.recent.value[0].id
        let titles = Self.chapters + (7...12).map { "Chapter \($0)" }
        let book = try! library.addBook(
            "Alice in Wonderland", titles.map { BookChapter(title: $0, text: $0 + "\n\n" + Self.alice) })
        let wheel = try! library.addText("Spin the wheel and watch")
        let meeting = try! library.addText("Dear all, the meeting moves")
        let now = Date()
        let used: [ItemID: (Date, Int)] = [
            welcome: (now, 8), book: (now - 1, 0), wheel: (now - 2, 9), meeting: (now - 86_400, 40),
        ]
        for i in library.items.indices {
            (library.items[i].usedAt, library.items[i].seconds) = used[library.items[i].id]!
        }
        library.items[library.items.firstIndex { $0.id == welcome }!].title = "Welcome back to the channel"
        library.restore(welcome)  // tells those who watch
        parts.page.state.change { $0.item = library.find(welcome) }
    }
}
#endif
