import Foundation
import Testing
@testable import Kit

private let kokoro = builtInVoices(.kokoro)[0]
private let book = [BookChapter(title: "One", text: "One. First. Words."), BookChapter(title: "Two", text: "Two. Second. Words.")]

private final class Setup {
    let library = FakeLibrary(), player = FakePlayer(), downloads = FakeDownloads(), sleep = FakeSleep()
    let shelf = FakeShelf(), reader = FakeReader(), timing = FakeTiming()
    let engines: FakeEngines
    let preferences: FakePreferences
    let page: PageModel

    init(_ first: Choices = Choices(), prepare: (FakeLibrary) -> ItemID? = { _ in nil }) {
        var first = first
        first.openItem = prepare(library)
        engines = FakeEngines("", timing)
        preferences = FakePreferences(first)
        page = PageModel(
            library: library, shelf: shelf, preferences: preferences, player: player, sleep: sleep, downloads: downloads,
            engines: engines, reader: reader, timing: timing, sampleText: "Hello there. I am Otis.")
    }
    var state: PageState { page.state.value }
    func finish(_ madeIn: MadeIn? = nil) async {
        player.state.change {
            $0.phase = .finished
            $0.madeIn = madeIn
        }
        await timing.pass(1)
    }
    func playing(_ sentence: Int) {
        player.state.change {
            $0.phase = .playing
            $0.sentence = sentence
        }
    }
    func openFile(_ file: ReadFile, _ name: String) async {
        reader.file = file
        let copy = temporaryFolder().appending(path: "copy")
        FileManager.default.createFile(atPath: copy.path, contents: Data())
        page.openFile(copy, name: name)
        await timing.pass(1)
        #expect(!FileManager.default.fileExists(atPath: copy.path))
    }
}

struct PageModelTests {
    @Test func `the first opening has a text ready to play`() {
        let s = Setup()
        #expect(s.state.text == "Hello there. I am Otis.")
        #expect(s.player.calls.contains("open 'Hello there. I am Otis.' PICO/otis 1.0 0"))
        #expect(s.preferences.choices.value.openItem == s.state.item!.id)
    }
    @Test func `a typed text is kept without asking`() async throws {
        let s = Setup()
        s.page.newText()
        #expect(s.state.notice == .lastTextInRecent && s.state.text == "")
        let version = s.state.version
        s.page.typed("My script.", cursor: 10)
        #expect(s.state.version == version)  // the text view has it already
        await s.timing.pass(1)
        #expect(try s.library.text(s.state.item!.id, chapter: 0) == "My script.")
        #expect(s.library.recent.value.count == 2)
        s.page.newText()
        s.page.acceptNotice()
        #expect(s.state.text == "My script." && s.state.version > version)
    }
    @Test func `pasting over a text does not lose it`() async throws {
        let s = Setup()
        let old = s.state.item!.id
        s.page.typed("Something else entirely, from another place.", cursor: 5)
        await s.timing.pass(1)
        #expect(try s.library.text(old, chapter: 0) == "Hello there. I am Otis.")
        #expect(s.state.item!.id != old)
        s.page.typed("Something else entirely, from another place!", cursor: 5)
        await s.timing.pass(1)
        #expect(s.library.recent.value.count == 2)  // a small change is the same text
    }
    @Test func `play after editing starts at the cursor, a new text at the beginning`() {
        let s = Setup()
        s.page.newText()
        s.page.typed("One here. Two here. Three here.", cursor: 31)
        s.page.playOrPause()
        #expect(s.player.calls.suffix(2) == ["open 'One here. Two here. Three here.' PICO/otis 1.0 0", "play"])
        #expect(!s.state.isEditing)
        s.playing(1)
        s.page.edit()
        #expect(s.state.isEditing && s.player.calls.last == "pause")
        #expect(s.state.cursor == 10)  // where the voice was
        s.page.typed("One here. Two there. Three here.", cursor: 15)
        s.page.playOrPause()
        #expect(s.player.calls.suffix(2) == ["open 'One here. Two there. Three here.' PICO/otis 1.0 1", "play"])
    }
    @Test func `a book goes on with the next chapter and keeps the place`() async {
        let s = Setup()
        await s.openFile(.book(title: "Alice", chapters: book), "alice.epub")
        #expect(s.state.chapters.count == 2 && !s.state.isEditing)
        s.page.playOrPause()
        s.playing(2)
        s.page.store()
        let id = s.state.item!.id
        #expect(s.library.find(id)!.sentence == 2)
        await s.finish()
        #expect(s.player.calls.suffix(2) == ["open 'Two. Second. Words.' PICO/otis 1.0 0", "play"])
        #expect(s.library.find(id)!.chapter == 1 && s.library.find(id)!.sentence == 0)
        s.sleep.stops = true
        s.page.openChapter(0)
        s.page.playOrPause()
        await s.finish()
        #expect(s.player.calls.last == "open 'Two. Second. Words.' PICO/otis 1.0 0")  // ready, but silent
    }
    @Test func `choosing the chapter that is open does not start it again`() async {
        let s = Setup()
        await s.openFile(.book(title: "Alice", chapters: book), "alice.epub")
        s.page.playOrPause()
        s.playing(2)
        let calls = s.player.calls
        s.page.openChapter(0)
        #expect(s.player.calls == calls)
    }
    @Test func `the place in a book is written every five seconds`() async {
        let s = Setup()
        await s.openFile(.book(title: "Alice", chapters: book), "alice.epub")
        let id = s.state.item!.id
        s.page.playOrPause()
        s.playing(1)
        s.playing(2)
        await s.timing.pass(6)
        #expect(s.library.find(id)!.sentence == 2)
    }
    @Test func `a book opens where it was, with its own voice`() {
        let s = Setup { library in
            let id = try! library.addBook("Alice", book)
            try! library.update(id) { ($0.chapter, $0.sentence, $0.voice, $0.speed) = (1, 2, "KOKORO/af_heart", 1.2) }
            return id
        }
        #expect(s.player.calls.last == "open 'Two. Second. Words.' KOKORO/af_heart 1.2 2")
        s.page.newText()
        #expect(s.state.voice == .standard)  // the book's voice stays with the book
    }
    @Test func `mobile data needs a yes, and a ready voice is only offered`() {
        let s = Setup()
        s.downloads.isOnWifi = false
        s.page.get([.kokoro], voice: kokoro)
        #expect(s.state.sheet == .mobileData([.kokoro], kokoro) && s.downloads.calls.isEmpty)
        s.page.getAnyway([.kokoro], voice: kokoro, mobileToo: false)
        #expect(s.downloads.calls == ["start kokoro false"] && s.state.sheet == nil)
        s.downloads.set(.kokoro, .waitingForWifi)
        #expect(s.state.notice == .downloading(.kokoro))
        s.downloads.set(.kokoro, .ready)
        #expect(s.state.notice == .downloadReady(kokoro) && s.state.voice == .standard)
        s.page.acceptNotice()
        #expect(s.state.voice == kokoro && s.player.calls.last == "voice KOKORO/af_heart")
        #expect(s.preferences.choices.value.voice == "KOKORO/af_heart" && s.state.notice == nil)
    }
    @Test func `a full device and a damaged model are told`() async {
        var choices = Choices()
        choices.voice = "KOKORO/af_heart"
        let s = Setup(choices)
        s.page.get([.kokoro], voice: nil)
        s.downloads.set(.kokoro, .noSpace(needed: 364, free: 210))
        #expect(s.state.sheet == .noSpace(.kokoro, needed: 364, free: 210))
        s.page.show(nil)
        s.player.onFault?(.damaged)
        await s.timing.pass(1)
        #expect(s.state.sheet == .damaged(.kokoro, isMissing: false))
        #expect(s.engines.closed == 1 && s.downloads.calls.last == "delete kokoro")
    }
    @Test func `text from elsewhere plays or waits`() async {
        let s = Setup()
        s.page.openText("Spin the wheel.", playsAtOnce: true)
        #expect(s.player.calls.last == "play")
        s.page.openText("Another one.", playsAtOnce: false)
        #expect(s.player.calls.last == "open 'Another one.' PICO/otis 1.0 0" && s.state.notice == .lastTextInRecent)
        s.page.openText(" https://example.com/a?b=c ", playsAtOnce: false)
        #expect(s.state.sheet == .onlyLink && s.state.text == "Another one.")
        await s.openFile(.noText, "Scan 12.pdf")
        #expect(s.state.sheet == .noText(file: "Scan 12.pdf") && s.state.opening == nil)
    }
    @Test func `a file that opens late does not take the page away`() async {
        let s = Setup()
        s.reader.file = .text("From the file.")
        s.page.openFile(temporaryFolder().appending(path: "none"), name: "a.txt")
        #expect(s.state.opening == "a.txt")
        s.page.newText()
        s.page.typed("Typed meanwhile.", cursor: 16)
        await s.timing.pass(1)
        #expect(s.state.text == "Typed meanwhile.")
        #expect(s.library.recent.value.contains { $0.title == "From the file." })
    }
    @Test func `tells once how fast it was`() async {
        let s = Setup()
        let fast = MadeIn(speech: 7, computing: 0.2)
        s.page.playOrPause()
        await s.finish(fast)
        #expect(s.state.tellsSpeed && s.state.isEditing)
        s.page.playOrPause()
        #expect(!s.state.tellsSpeed)
        await s.finish(fast)
        #expect(!s.state.tellsSpeed)
    }
    @Test func `tapping the open text in Recent changes nothing`() {
        let s = Setup()
        s.page.playOrPause()
        let calls = s.player.calls
        s.page.open(s.state.item!.id)
        #expect(s.player.calls == calls)
    }
    @Test func `the place of a book stays with its book`() async {
        let s = Setup()
        await s.openFile(.book(title: "Alice", chapters: book), "alice.epub")
        let id = s.state.item!.id
        s.page.playOrPause()
        s.playing(2)
        s.page.openText("Another text. With more.", playsAtOnce: true)
        s.playing(1)
        await s.timing.pass(6)
        #expect(s.library.find(id)!.sentence == 2)
    }
    @Test func `a full device keeps the typed text and speaks it`() async {
        let s = Setup()
        s.page.newText()
        s.library.isFull = true
        s.page.typed("My script.", cursor: 10)
        await s.timing.pass(1)
        #expect(s.player.calls.last == "pause full")
        s.page.playOrPause()
        #expect(s.player.calls.contains("open 'My script.' PICO/otis 1.0 0") && s.player.calls.last == "play")
        s.page.newText()
        #expect(s.state.text == "My script.")
    }
    @Test func `removing the open text leaves an empty page, and undo brings it back`() {
        let s = Setup()
        let id = s.state.item!.id
        s.page.remove(id)
        #expect(s.state.text == "" && s.state.item == nil && s.state.notice == nil)
        #expect(s.library.recent.value.isEmpty)
        s.library.restore(id)
        #expect(s.library.recent.value.map(\.id) == [id])
    }
    @Test func `deleting the voice that speaks goes back to Otis`() async throws {
        let s = Setup()
        let mine = Voice(.chatterbox, "own-1", "Me", file: "own-1.cbv")
        try s.shelf.add(mine)
        s.page.choose(mine)
        await s.page.delete(mine)
        #expect(s.state.voice == .standard && s.engines.forgotten == [mine] && s.shelf.voices.value.isEmpty)
        #expect(s.player.calls.last == "voice PICO/otis")
    }
    @Test func `nothing changes while a file is being saved`() {
        let s = Setup()
        s.player.state.change { $0.isLocked = true }
        let calls = s.player.calls, text = s.state.text
        s.page.newText()
        s.page.typed("x", cursor: 1)
        s.page.choose(kokoro)
        s.page.playOrPause()
        #expect(s.player.calls == calls && s.state.text == text && s.state.voice == .standard)
        s.page.openText("Kept for later.", playsAtOnce: true)
        #expect(s.library.recent.value.count == 2 && s.state.text == text)
    }
    @Test func `a text that was deleted does not come back`() async {
        let s = Setup()
        s.page.typed("", cursor: 0)
        await s.timing.pass(1)
        #expect(s.preferences.choices.value.openItem == nil)
    }
    @Test func `of two shared files the last one is on the page`() async {
        let s = Setup()
        let page = PageModel(
            library: s.library, shelf: s.shelf, preferences: s.preferences, player: s.player, sleep: s.sleep,
            downloads: s.downloads, engines: s.engines, reader: NamedReader(), timing: s.timing, sampleText: "")
        page.openFile(temporaryFolder().appending(path: "one"), name: "one.txt")
        page.openFile(temporaryFolder().appending(path: "two"), name: "two.txt")
        await s.timing.pass(1)
        #expect(page.state.value.text == "two.txt")
        page.openFile(temporaryFolder().appending(path: "three"), name: "three.txt")
        page.openFile(temporaryFolder().appending(path: "four"), name: "scan.pdf")
        await s.timing.pass(1)
        #expect(page.state.value.text == "three.txt" && page.state.value.sheet == .noText(file: "scan.pdf"))
        #expect(page.state.value.opening == nil)
    }
}

private final class NamedReader: FileReader {
    func read(_ file: URL, name: String) async -> ReadFile { name.hasSuffix(".pdf") ? .noText : .text(name) }
}
