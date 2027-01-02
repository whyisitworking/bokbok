import Foundation
import Testing
@testable import Kit

struct LibraryTests {
    private let folder = temporaryFolder()
    private func library() -> StoredLibrary {
        var clock = 1000.0
        return StoredLibrary(folder) {
            clock += 1
            return Date(timeIntervalSince1970: clock)
        }
    }
    private let alice = [BookChapter(title: "One", text: "Text one"), BookChapter(title: "Two", text: "Text two")]

    @Test func `keeps the newest first`() throws {
        let library = library()
        let first = try library.addText("First text.\nSecond line"), second = try library.addText("Another")
        #expect(library.recent.value.map(\.id) == [second, first])
        #expect(library.find(first)!.title == "First text. Second line")
        try library.setText(first, "Changed")
        #expect(library.recent.value[0].id == first)
        #expect(try library.text(first, chapter: 0) == "Changed")
    }
    @Test func `everything is there after a restart`() throws {
        let text = String(repeating: "A very long text 🙂. ", count: 80_000)
        let one = try library().addText(text)
        let book = try library().addBook("Alice", alice)
        try library().update(book) { ($0.chapter, $0.sentence, $0.voice, $0.speed) = (1, 7, "KOKORO/af_heart", 1.2) }
        let again = library()
        #expect(try again.text(one, chapter: 0) == text)
        let item = again.find(book)!
        #expect(item.chapter == 1 && item.sentence == 7 && item.voice == "KOKORO/af_heart" && item.speed == 1.2)
        #expect(try again.text(book, chapter: 1) == "Text two")
        #expect(again.chapters(book).map(\.title) == ["One", "Two"])
    }
    @Test func `a book opened again keeps its place`() throws {
        let library = library()
        let id = try library.addBook("Alice", alice)
        try library.update(id) { ($0.chapter, $0.sentence) = (1, 7) }
        let other = try library.addText("Later")
        library.remove(id)
        #expect(try library.addBook("Alice", alice) == id)
        #expect(library.recent.value.map(\.id) == [id, other])
        #expect(library.find(id)!.sentence == 7)
        #expect(try library.addBook("Alice", [alice[0]]) != id)
    }
    @Test func `removing can be undone until the next start`() throws {
        let library = library()
        let id = try library.addText("Keep me"), gone = try library.addText("Not me")
        library.remove(id)
        library.remove(gone)
        #expect(library.recent.value.isEmpty)
        library.restore(id)
        let again = self.library()
        #expect(again.recent.value.map(\.id) == [id])
        #expect(again.find(gone) == nil)
    }
    @Test func `stays out of backups, and one damaged item does not hide the others`() throws {
        let id = try library().addText("Fine")
        #expect(try folder.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true)
        let broken = folder.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: broken, withIntermediateDirectories: true)
        try Data("{".utf8).write(to: broken.appending(path: "item.json"))
        #expect(library().recent.value.map(\.id) == [id])
    }
}

struct SmallStoreTests {
    @Test func `voices stay, and a deleted one takes its file with it`() throws {
        let folder = temporaryFolder()
        let mine = Voice(.chatterbox, "own-1", "Me", file: "own-1.cbv"), mix = Voice(.nano, "otis:70+edith:30", "Otis and Edith")
        let file = folder.appending(path: "own-1.cbv")
        let shelf = StoredShelf(folder)
        try Data([1]).write(to: file)
        try shelf.add(mine)
        try shelf.add(mix)
        #expect(StoredShelf(folder).voices.value == [mine, mix])
        try shelf.delete(mine)
        #expect(StoredShelf(folder).voices.value == [mix])
        #expect(!FileManager.default.fileExists(atPath: file.path))
        #expect(try folder.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true)
    }
    @Test func `choices stay`() {
        let defaults = UserDefaults(suiteName: "kit-tests-\(UUID().uuidString)")!
        #expect(StoredPreferences(defaults).choices.value == Choices())
        StoredPreferences(defaults).change { ($0.speed, $0.captions, $0.wanted) = (1.2, true, [Wanted(.kokoro, mobileToo: true)]) }
        let again = StoredPreferences(defaults).choices.value
        #expect(again.speed == 1.2 && again.captions && again.wanted == [Wanted(.kokoro, mobileToo: true)])
    }
    @Test func `the inbox gives everything once, in order`() throws {
        let inbox = Inbox(temporaryFolder())
        let file = temporaryFolder().appending(path: "x")
        try Data("Hi".utf8).write(to: file)
        try inbox.put("One")
        try inbox.put(file, name: "My Book.epub")
        try inbox.put("Two")
        let all = inbox.take()
        #expect(all.count == 3 && all[0] == .text("One", playsAtOnce: false) && all[2] == .text("Two", playsAtOnce: false))
        guard case .file(let copy, "My Book.epub") = all[1] else { Issue.record(); return }
        #expect(try Data(contentsOf: copy) == Data("Hi".utf8))
        #expect(inbox.take().isEmpty)
    }
    @Test func `a report holds only what the person agreed to`() {
        #expect(String(decoding: reportJSON(Report(.harmful, "It says \"x\"\nand more", text: nil), version: "1.0"), as: UTF8.self)
            == #"{"fields":{"kind":{"stringValue":"HARMFUL"},"version":{"stringValue":"1.0"},"words":{"stringValue":"It says \"x\"\nand more"}}}"#)
        #expect(String(decoding: reportJSON(Report(.other, "", text: "Hi"), version: "1.0"), as: UTF8.self)
            == #"{"fields":{"kind":{"stringValue":"OTHER"},"text":{"stringValue":"Hi"},"version":{"stringValue":"1.0"},"words":{"stringValue":""}}}"#)
    }
}
