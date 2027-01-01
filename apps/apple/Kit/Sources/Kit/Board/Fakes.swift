#if DEBUG
import Foundation

// For the tests and for the board.

/// Time that only passes when a test says so.
public final class FakeTiming: Timing {
    public private(set) var now = 0.0
    private var waiting: [(time: Double, later: Later)] = []
    public init() {}

    public func after(_ seconds: Double, _ work: @escaping () -> Void) -> Later {
        let later = Later(work)
        waiting.append((now + max(seconds, 0), later))
        return later
    }

    public func pass(_ seconds: Double) async {
        let end = now + seconds
        await settle()
        while let next = waiting.indices.min(by: { waiting[$0].time < waiting[$1].time }), waiting[next].time <= end + 1e-9 {
            let (time, later) = waiting.remove(at: next)
            now = max(now, time)
            if later.work == nil { continue }
            later.run()
            await settle()
        }
        now = end
    }

    /// Lets all tasks of the main actor go on that can.
    public func settle() async { for _ in 0..<50 { await Task.yield() } }

    public func sleep(_ seconds: Double) async {
        await withCheckedContinuation { continuation in _ = after(seconds) { continuation.resume() } }
    }
}

/// Speaks every character (UTF-16 unit) for 10 ms: 240 samples with its place in `whole` as their value, or 0 for a space.
public final class FakeEngines: Engines {
    public struct Request: Equatable {
        public var text: String
        public var voice: Voice
        public var speed: Double
    }
    public let whole: String
    public var requests: [Request] = []
    public var sentencesPerPiece = 1
    public var secondsPerPiece = 0.0
    /// How many were made in all.
    public var pieces = 0
    public var closed = 0
    public var forgotten: [Voice] = []
    public var fault: EngineFault?
    let timing: FakeTiming
    private var newest: Source?

    public init(_ whole: String, _ timing: FakeTiming) { (self.whole, self.timing) = (whole, timing) }

    public func engine(for voice: Voice, options: EngineOptions) async throws -> any SpeechEngine { Engine(self) }
    public func close() async {
        closed += 1
        newest = nil
    }
    public func forget(_ voice: Voice) async { forgotten.append(voice) }

    private final class Engine: SpeechEngine {
        let all: FakeEngines
        init(_ all: FakeEngines) { self.all = all }
        func speak(_ text: String, voice: Voice, speed: Double) -> any PieceSource {
            all.requests.append(Request(text: text, voice: voice, speed: speed))
            let source = Source(all, text)
            all.newest = source
            return source
        }
    }

    private final class Source: PieceSource {
        let all: FakeEngines
        let offset: Int
        var at = 0
        var parts: ArraySlice<String>

        init(_ all: FakeEngines, _ text: String) {
            self.all = all
            offset = all.whole.length - text.length  // the player always speaks to the end of the text
            var sentences: [String] = []
            let pattern = try! NSRegularExpression(pattern: "[^.]+\\.?\\s*")
            for match in pattern.matches(in: text, range: NSRange(location: 0, length: text.length)) {
                sentences.append((text as NSString).substring(with: match.range))
            }
            let count = all.sentencesPerPiece
            parts = stride(from: 0, to: sentences.count, by: count).map {
                sentences[$0..<min($0 + count, sentences.count)].joined()
            }[...]
        }

        func next() async throws -> Piece? {
            if let fault = all.fault { throw fault }
            while let text = parts.first {
                if all.secondsPerPiece > 0 { await all.timing.sleep(all.secondsPerPiece) } else { await Task.yield() }
                try Task.checkCancellation()
                if all.newest !== self { throw EngineFault.replaced }
                parts.removeFirst()
                all.pieces += 1
                let from = at
                at += text.length
                if text.contains(where: { $0.isLetter || $0.isNumber }) { return piece(text, from) }
            }
            return nil
        }

        private func piece(_ text: String, _ from: Int) -> Piece {
            var samples: [Float] = []
            for (i, unit) in text.utf16.enumerated() {
                let value: Float = unit == 32 || unit == 10 ? 0 : Float(offset + from + i) / 32767
                samples += Array(repeating: value, count: 240)
            }
            return Piece(samples, fakeWords(text).map { Word($0.moved(by: from), ($0.lowerBound + from) * 240, ($0.upperBound + from) * 240) })
        }
    }
}

/// Where the words are that have a letter or a number.
nonisolated public func fakeWords(_ text: String) -> [Range<Int>] {
    try! NSRegularExpression(pattern: "\\S+").matches(in: text, range: NSRange(location: 0, length: text.length)).filter {
        (text as NSString).substring(with: $0.range).contains { $0.isLetter || $0.isNumber }
    }.map { $0.range.location..<$0.range.location + $0.range.length }
}

nonisolated extension Range<Int> {
    public func moved(by distance: Int) -> Range<Int> { lowerBound + distance..<upperBound + distance }
}

/// Plays in the time of the test.
public final class FakeOutput: SoundOutput {
    private let timing: any Timing
    /// Since the last flush.
    public var written: [Int16] = []
    public var flushes = 0
    public var volume = 1.0
    public var fails = false
    private var before = 0
    private var since: Double?

    public init(_ timing: any Timing) { self.timing = timing }

    public var heard: Int { min(written.count, before + (since.map { Int((timing.now - $0) * 24_000) } ?? 0)) }
    public var room: Int { 24_000 - (written.count - heard) }
    private func settle() {
        before = heard
        if since != nil { since = timing.now }
    }
    public func write(_ samples: [Int16]) {
        precondition(samples.count <= room)
        settle()  // silence that passed meanwhile does not count
        written += samples
    }
    public func play() throws {
        if fails { throw CocoaError(.featureUnsupported) }
        if since == nil { since = timing.now }
    }
    public func pause() {
        before = heard
        since = nil
    }
    public func flush() {
        written = []
        before = 0
        if since != nil { since = timing.now }
        flushes += 1
    }
    public func setVolume(_ volume: Double) { self.volume = volume }

    /// The places in the text that were given to the loudspeaker since the last flush.
    public var places: [Int] {
        var seen = Set<Int16>()
        return written.filter { $0 != 0 && seen.insert($0).inserted }.map(Int.init)
    }
    public var firstPlace: Int { written.first { $0 != 0 }.map(Int.init) ?? -1 }
}

public final class FakeRights: SoundRights {
    public var onLost: ((Cause) -> Void)?
    public var isGranted = true
    public var isHeld = false
    public init() {}
    public func take() -> Bool {
        isHeld = isGranted
        return isGranted
    }
    public func giveBack() { isHeld = false }
    public func lose(_ cause: Cause) {
        isHeld = false
        onLost?(cause)
    }
}

nonisolated public final class FakeSound: MadeSound {
    public let sentences: Int
    private let samples: Int
    private let all: [[Word]]
    /// The same number of samples and, if there is only one list, the same words in every sentence.
    public init(sentences: Int, samples: Int, words: [[Word]]) { (self.sentences, self.samples, all) = (sentences, samples, words) }
    public func size(_ sentence: Int) -> Int { samples }
    public func read(_ sentence: Int, from: Int, count: Int) throws -> [Int16] {
        Array(repeating: 1, count: max(min(count, samples - from), 0))
    }
    public func words(_ sentence: Int) -> [Word] { all.count == 1 ? all[0] : all[sentence] }
}

/// Remembers what it was told, such as "jump 3". The test changes ``state`` itself.
public final class FakePlayer: SpeechPlayer {
    public var calls: [String] = []
    public let state = Live(PlayerState())
    public let sentences = Live<[Range<Int>]>([])
    public var onFault: ((EngineFault) -> Void)?
    public var made: (any MadeSound)?
    public var makeFault: (any Error)?
    public init() {}

    public func open(_ text: String, voice: Voice, speed: Double, sentence: Int) {
        calls.append("open '\(text)' \(voice.key) \(speed) \(sentence)")
        sentences.set(splitSentences(text))
        var new = PlayerState()
        new.phase = sentences.value.isEmpty ? .empty : .ready
        new.sentence = sentence
        state.set(new)
    }
    public func play() {
        calls.append("play")
        state.change {
            $0.phase = .playing
            $0.cause = nil
        }
    }
    public func pause(_ cause: Cause?) {
        calls.append(cause.map { "pause \($0)" } ?? "pause")
        state.change {
            $0.phase = .paused
            $0.cause = cause
        }
    }
    public func jump(to sentence: Int) { calls.append("jump \(sentence)") }
    public func jump(by seconds: Int) { calls.append("jump by \(seconds)") }
    public func jump(toFraction fraction: Double) { calls.append("jump to \(fraction)") }
    public func set(voice: Voice) { calls.append("voice \(voice.key)") }
    public func set(speed: Double) { calls.append("speed \(speed)") }
    public func set(options: EngineOptions) { calls.append("options") }
    public func fadeOut() { calls.append("fade") }
    public func makeAll(_ onProgress: @escaping (Double, Double) -> Void) async throws -> any MadeSound {
        calls.append("make")
        if let makeFault { throw makeFault }
        onProgress(1, 2)
        return made!
    }
    public func unlock() { calls.append("unlock") }
}

public final class FakePreferences: Preferences {
    public let choices: Live<Choices>
    public init(_ first: Choices = Choices()) { choices = Live(first) }
    public func change(_ edit: (inout Choices) -> Void) { choices.change(edit) }
}

public final class FakeLibrary: Library {
    public let recent = Live<[Item]>([])
    public var items: [Item] = []
    public var isFull = false
    private var texts: [ItemID: [String]] = [:]
    private var books: [ItemID: [ChapterInfo]] = [:]
    private var clock = 0.0
    public init() {}

    private func publish() { recent.set(items.filter { !$0.isRemoved }.sorted { $0.usedAt > $1.usedAt }) }
    private func check() throws { if isFull { throw CocoaError(.fileWriteOutOfSpace) } }
    private func add(_ title: String, _ parts: [String], isBook: Bool) throws -> ItemID {
        try check()
        clock += 1
        let item = Item(id: UUID(), isBook: isBook, title: title, usedAt: Date(timeIntervalSince1970: clock))
        items.append(item)
        texts[item.id] = parts
        publish()
        return item.id
    }
    public func find(_ id: ItemID) -> Item? { items.first { $0.id == id } }
    public func addText(_ text: String) throws -> ItemID { try add(String(text.prefix(80)), [text], isBook: false) }
    public func setText(_ id: ItemID, _ text: String) throws {
        try check()
        texts[id] = [text]
    }
    public func addBook(_ title: String, _ chapters: [BookChapter]) throws -> ItemID {
        let id = try add(title, chapters.map(\.text), isBook: true)
        books[id] = chapters.map { ChapterInfo(title: $0.title, characters: $0.text.length) }
        return id
    }
    public func chapters(_ id: ItemID) -> [ChapterInfo] { books[id] ?? [] }
    public func text(_ id: ItemID, chapter: Int) throws -> String { texts[id]![chapter] }
    public func update(_ id: ItemID, _ edit: (inout Item) -> Void) throws {
        try check()
        clock += 1
        let i = items.firstIndex { $0.id == id }!
        edit(&items[i])
        items[i].usedAt = Date(timeIntervalSince1970: clock)
        publish()
    }
    public func remove(_ id: ItemID) {
        items[items.firstIndex { $0.id == id }!].isRemoved = true
        publish()
    }
    public func restore(_ id: ItemID) {
        items[items.firstIndex { $0.id == id }!].isRemoved = false
        publish()
    }
}

public final class FakeDownloads: Downloads {
    public let states: Live<[Download: DownloadState]>
    public var calls: [String] = []
    public var isOnWifi = true
    public let picoSize: Int64 = 55_000_000
    public init(ready: [Download] = []) {
        states = Live(Dictionary(uniqueKeysWithValues: Download.allCases.map { ($0, ready.contains($0) ? .ready : .absent) }))
    }
    public func size(_ download: Download) -> Int64 {
        switch download {
        case .nano: 95_000_000
        case .mini: 355_000_000
        case .kokoro: 364_000_000
        case .chatterbox: 494_000_000
        case .voiceMaker: 268_000_000
        }
    }
    public func start(_ download: Download, mobileToo: Bool) { calls.append("start \(download) \(mobileToo)") }
    public func cancel(_ download: Download) { calls.append("cancel \(download)") }
    public func delete(_ download: Download) async {
        calls.append("delete \(download)")
        set(download, .absent)
    }
    public func set(_ download: Download, _ state: DownloadState) { states.change { $0[download] = state } }
}

public final class FakeShelf: VoiceShelf {
    public let voices: Live<[Voice]>
    public let folder = FileManager.default.temporaryDirectory
    public init(_ first: [Voice] = []) { voices = Live(first) }
    public func add(_ voice: Voice) throws { voices.change { $0.append(voice) } }
    public func delete(_ voice: Voice) throws { voices.change { $0.removeAll { $0 == voice } } }
}

public final class FakeSleep: SleepTimer {
    public let state = Live(Sleep.off)
    public var stops = false
    public init() {}
    public func set(_ sleep: Sleep) { state.set(sleep) }
    public func stopsAtChapterEnd() -> Bool { stops }
}

public final class FakeReader: FileReader {
    public var file = ReadFile.noText
    public init() {}
    public func read(_ file: URL, name: String) async -> ReadFile { self.file }
}

public final class FakePreviews: Previews {
    public let playing = Live<String?>(nil)
    public init() {}
    public func hear(_ voice: Voice, options: EngineOptions) { playing.set(voice.key) }
    public func hear(_ voice: Voice, saying text: String, options: EngineOptions) { playing.set(voice.key) }
    public func hear(key: String, samples: [Float], sampleRate: Int) { playing.set(key) }
    public func hear(key: String, file: URL) { playing.set(key) }
    public func stop() { playing.set(nil) }
}

public final class FakeMicrophone: Microphone {
    /// Nil: no sound.
    public var seconds: Double?
    public var allowed = true
    public init(seconds: Double?) { self.seconds = seconds }
    public func isAllowed() async -> Bool { allowed }
    public func record(_ onSeconds: @escaping (Double) -> Void) async -> [Float]? {
        guard let seconds else { return nil }
        onSeconds(seconds)
        return Array(repeating: 0.1, count: Int(seconds * Double(recordingRate)))
    }
    public func stop() {}
}
#endif
