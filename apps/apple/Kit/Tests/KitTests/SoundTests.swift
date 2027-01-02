import Foundation
import Testing
@testable import Kit

func temporaryFolder() -> URL {
    let folder = FileManager.default.temporaryDirectory.appending(path: "kit-\(UUID().uuidString)")
    try! FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    return folder
}

struct PieceCutterTests {
    private let text = "One two. Three. Four five six."
    private let sentences = [0..<9, 9..<16, 16..<30]

    /// One character is 240 samples. Letters are loud, spaces silent.
    private func piece(_ from: Int, _ to: Int, base: Int = 0) -> Piece {
        let part = text.part(from..<to)
        return Piece(
            part.utf16.flatMap { Array(repeating: $0 == 32 ? Float(0) : 0.5, count: 240) },
            fakeWords(part).map { word in
                let word = word.moved(by: from - base)
                return Word(word, word.lowerBound * 240, word.upperBound * 240)
            })
    }

    @Test func `cuts a piece in the silence between sentences`() {
        var cutter = PieceCutter(text, sentences, first: 0)
        let parts = cutter.cut(piece(0, 30))
        #expect(parts.map(\.sentence) == [0, 1, 2])
        #expect(parts.allSatisfy { $0.isComplete })
        #expect(parts.map(\.samples.count).reduce(0, +) == 30 * 240)  // nothing lost
        #expect(abs(parts[0].samples.count - 2040) <= 120)  // in the space after "two."
        #expect(parts[1].words.map(\.source) == [9..<15])
        #expect((0...240).contains(parts[1].words[0].start))
    }
    @Test func `a sentence can come in two pieces`() {
        var cutter = PieceCutter(text, sentences, first: 0)
        let first = cutter.cut(piece(0, 21))  // up to "Four "
        #expect(!first.last!.isComplete)
        let second = cutter.cut(piece(21, 30))
        #expect(second.map(\.sentence) == [2])
        #expect(second[0].isComplete)
        #expect(second[0].words[0].start == first.last!.samples.count)  // counted from the start of the sentence
    }
    @Test func `the end of a sentence is known without waiting for the next piece`() {
        var cutter = PieceCutter(text, sentences, first: 0)
        #expect(cutter.cut(piece(0, 9)).map(\.isComplete) == [true])
    }
    @Test func `places are those of the whole text after a jump`() {
        var cutter = PieceCutter(text, sentences, first: 1)
        let parts = cutter.cut(piece(9, 30, base: 9))
        #expect(parts.map(\.sentence) == [1, 2])
        #expect(parts[0].words.map(\.source) == [9..<15])
    }
    @Test func `what cannot be spoken is complete and silent`() {
        var cutter = PieceCutter("Hi. *** 🙂. Yes.", [0..<4, 4..<12, 12..<16], first: 0)
        let parts = cutter.cut(Piece(Array(repeating: 0.5, count: 480), [Word(0..<3, 0, 240), Word(12..<16, 240, 480)]))
        #expect(parts.map(\.sentence) == [0, 1, 2])
        #expect(parts[1].samples.isEmpty && parts[1].isComplete)
        #expect(cutter.end().isEmpty)
        var nothing = PieceCutter("***", [0..<3], first: 0)
        #expect(nothing.end() == [Part(0, [], [], isComplete: true)])
    }
    @Test func `a number that reaches into the next line is spoken`() {
        var cutter = PieceCutter("Born in 1995\n1996", [0..<13, 13..<17], first: 0)
        let words = [Word(0..<4, 0, 240), Word(5..<7, 240, 480), Word(8..<17, 480, 720), Word(8..<17, 720, 960)]
        let parts = cutter.cut(Piece(Array(repeating: 0.5, count: 960), words))
        #expect(parts.map(\.sentence) == [0] && parts[0].isComplete && parts[0].samples.count == 960)
        #expect(cutter.end().map(\.sentence) == [1])
    }
    @Test func `rounds like the library`() {
        #expect(toPcm([1, -1, 1.5, 0, 1 / 32767]) == [32767, -32767, 32767, 0, 1])
    }
}

struct SoundStoreTests {
    private func part(_ sentence: Int, _ value: Int16, _ size: Int, complete: Bool = true) -> Part {
        Part(sentence, Array(repeating: value, count: size), [Word(0..<2, 0, 10)], isComplete: complete)
    }
    private func store(_ sentences: Int) throws -> SoundStore {
        try SoundStore(temporaryFolder().appending(path: "sound"), sentences: sentences)
    }
    private func all(_ store: SoundStore, _ sentence: Int) throws -> [Int16] {
        var out: [Int16] = []
        while true {
            let next = try store.read(sentence, from: out.count, count: 7)
            if next.isEmpty { return out }
            out += next
        }
    }

    @Test func `gives back what was put in, in any order`() throws {
        let store = try store(4)
        try store.add(part(2, -7, 20))
        try store.add(part(0, 5, 10, complete: false))
        try store.add(part(0, 6, 10))
        let sound2 = try all(store, 2)
        #expect(sound2 == Array(repeating: -7, count: 20))
        let sound0 = try all(store, 0)
        #expect(sound0 == Array(repeating: 5, count: 10) + Array(repeating: 6, count: 10))
        #expect(store.words(0).count == 2)
        #expect(store.firstMissing(from: 0) == 1 && store.firstMissing(from: 2) == 3)
        store.close()
    }
    @Test func `forgets a half sentence, and ignores one that is there already`() throws {
        let store = try store(2)
        try store.add(part(0, 1, 10))
        try store.add(part(0, 9, 10))
        #expect(store.size(0) == 10)
        try store.add(part(1, 2, 10, complete: false))
        store.dropIncomplete()
        #expect(store.size(1) == 0 && store.firstMissing(from: 0) == 1)
        try store.add(part(1, 3, 5))
        let sound1 = try all(store, 1)
        #expect(sound1 == [3, 3, 3, 3, 3])
        #expect(store.firstMissing(from: 0) == 2)
    }
}

struct SleepClockTests {
    @Test func `counts only while it plays, then fades out`() async {
        let timing = FakeTiming(), player = FakePlayer()
        let clock = SleepClock(player: player, timing: timing)
        player.play()
        clock.set(.minutes(15))
        await timing.pass(14 * 60 + 30)
        #expect(clock.state.value == .minutes(1))
        player.pause(nil)
        await timing.pass(3600)
        #expect(clock.state.value == .minutes(1))
        player.play()
        await timing.pass(31)
        #expect(player.calls.last == "fade")
        #expect(clock.state.value == .off)
        #expect(clock.stopsAtChapterEnd())  // a chapter that ends while the sound fades out is the last one too
        #expect(!clock.stopsAtChapterEnd())
    }
    @Test func `stops at the end of the chapter, once`() {
        let clock = SleepClock(player: FakePlayer(), timing: FakeTiming())
        #expect(!clock.stopsAtChapterEnd())
        clock.set(.endOfChapter)
        #expect(clock.stopsAtChapterEnd())
        #expect(clock.state.value == .off)
        #expect(!clock.stopsAtChapterEnd())
    }
}
