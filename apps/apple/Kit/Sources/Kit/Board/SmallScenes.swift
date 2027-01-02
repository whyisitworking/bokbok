#if DEBUG
import Foundation

extension Board {
    static var smallScenes: [BoardScene] {
        [
            BoardScene("Sleep") { board in
                board.openAlice()
                board.playing("sister")
                board.parts.page.show(.sleepTimer)
            },
            BoardScene("Chapters") { board in
                board.openBook(minutes: [12, 11, 9, 14, 12])
                board.parts.page.show(.chapters)
            },
            BoardScene("LinkOnly") { $0.parts.page.show(.onlyLink) },
            BoardScene("FileFailed") { $0.parts.page.show(.noText(file: "Scan 12.pdf")) },
            BoardScene("FileLocked") { $0.parts.page.show(.lockedBook) },
            BoardScene("EngineDelete") { board in
                board.addOwnVoice()
                board.shell.path = [.downloads]
                board.parts.page.show(.deleteDownload(.chatterbox))
            },
            BoardScene("OwnDelete") { board in
                let me = board.addOwnVoice()
                board.shell.path = [.downloads]
                board.parts.page.show(.deleteVoice(me))
            },
            BoardScene("Recent") { board in
                board.fillRecent()
                RecentList.boardRemoved = nil
            },
            BoardScene("RecentUndo") { board in
                let id = board.fillRecent()
                board.library.remove(id)
                RecentList.boardRemoved = (board.parts, board.library.find(id)!)
            },
            BoardScene("RecentEmpty") { board in
                for item in board.library.recent.value { board.parts.page.remove(item.id) }
                board.shell.path = [.recent]
                RecentList.boardRemoved = nil
            },
        ]
    }

    @discardableResult
    private func addOwnVoice() -> Voice {
        let me = Voice(.chatterbox, "own-1", Words.ownDefaultName, file: "own-1")
        try! shelf.add(me)
        return me
    }

    /// A book whose chapters take this long.
    private func openBook(minutes: [Int]) {
        let perSecond = 100_000 / Double(estimatedSeconds(100_000))
        let book = zip(Self.chapters, minutes).map { title, minutes in
            BookChapter(title: title, text: String(repeating: "a ", count: Int(Double(minutes * 60) * perSecond / 2)))
        }
        parts.page.open(try! library.addBook("Alice in Wonderland", book))
    }

    /// A book that is heard, two texts of today and one of yesterday. Returns the first text.
    @discardableResult
    private func fillRecent() -> ItemID {
        let welcome = library.recent.value[0].id
        let wheel = try! library.addText("Spin the wheel and watch")
        let meeting = try! library.addText("Dear all, the meeting moves")
        openAlice()
        playing("sister")
        let now = Date()
        let used: [ItemID: (Date, Int)] = [
            parts.page.state.value.item!.id: (now, 0), welcome: (now - 1, 8), wheel: (now - 2, 9), meeting: (now - 86_400, 40),
        ]
        for i in library.items.indices {
            (library.items[i].usedAt, library.items[i].seconds) = used[library.items[i].id]!
        }
        library.items[library.items.firstIndex { $0.id == welcome }!].title = "Welcome back to the channel"
        library.restore(welcome)  // tells those who watch
        shell.path = [.recent]
        return welcome
    }
}
#endif
