import CBokbok
import Foundation
import Testing
@testable import Bokbok

/// One test at a time in all suites, because some of them measure time.
@Suite(.serialized) enum AllTests {}

extension AllTests { @Suite struct EngineTests {
    /// At least 4 pieces.
    let text = String(repeating: "One more sentence about the kitten and the moon. ", count: 40)


    @Test func sameSamplesAsTheCApi() async throws {
        let tts = try await BokbokTTS(pico())
        #expect(try await pieces(tts.stream("Hello there.")) == speakWithTheCApi("Hello there."))
    }

    @Test func voicesStartWithTheDefault() async throws {
        // Two engines, since the noise in the voice moves on with every piece of an engine.
        let (tts, other) = (try await BokbokTTS(pico()), try await BokbokTTS(pico()))
        #expect(tts.voices.count == 4)
        let byDefault = try await pieces(tts.stream("Hello there."))
        #expect(try await pieces(other.stream("Hello there.", voice: other.voices[0])) == byDefault)
    }

    @Test func computesOnlyOnDemand() async throws {
        let expected = try speakWithTheCApi(text)
        try #require(expected.count >= 4)
        let tts = try await BokbokTTS(pico())
        var stream = tts.stream(text).makeAsyncIterator()
        #expect(try await stream.next()?.samples == expected[0])
        try await Task.sleep(for: .seconds(1))

        // What the engine makes next tells how many pieces the stream has already taken from it.
        let request = try #require(stream.request)
        let asked = ContinuousClock.now
        let piece = try #require(try await tts.engine.next(request))
        #expect(ContinuousClock.now - asked >= piece.computing)
        let computed = try #require(expected.firstIndex(of: piece.samples))
        #expect(computed <= 2)
    }

    @Test func newestWins() async throws {
        let tts = try await BokbokTTS(pico())
        var first = tts.stream(text).makeAsyncIterator()
        #expect(try await first.next() != nil)
        #expect(try await !pieces(tts.stream("Hello there.")).isEmpty)
        await #expect(throws: BokbokError.replaced) { try await first.next() }
        #expect(try await first.next() == nil)
    }

    @Test func newestWinsWhileComputing() async throws {
        let tts = try await openSlow()
        let first = try await computing(tts)
        let start = ContinuousClock.now
        async let second = pieces(tts.stream("Hello there."))
        await #expect(throws: BokbokError.replaced) { try await first.value }
        #expect(ContinuousClock.now - start < atOnce)
        #expect(try await !second.isEmpty)
    }

    @Test func abandonedStreamDoesNotBlock() async throws {
        let tts = try await BokbokTTS(pico())
        for try await _ in tts.stream(text) { break }
        #expect(try await !pieces(tts.stream("Hello there.")).isEmpty)
    }

    @Test func cancelEndsWithCancellation() async throws {
        let tts = try await openSlow()
        let speech = try await computing(tts)
        let start = ContinuousClock.now
        speech.cancel()
        await #expect(throws: CancellationError.self) { try await speech.value }
        #expect(ContinuousClock.now - start < atOnce)
        #expect(try await !pieces(tts.stream("Hello there.")).isEmpty)
    }

    @Test func closeReturnsAtOnce() async throws {
        let tts = try await openSlow()
        let speech = try await computing(tts)
        let start = ContinuousClock.now
        tts.close()
        #expect(ContinuousClock.now - start < atOnce)
        await #expect(throws: BokbokError.closed) { try await speech.value }
        await #expect(throws: BokbokError.closed) { try await pieces(tts.stream("Hello there.")) }
        tts.close()
    }

    @Test func oddTexts() async throws {
        let tts = try await BokbokTTS(pico())
        #expect(try await pieces(tts.stream("")).isEmpty)
        for text in [" \n", "...", "🙂", "a\u{0}b"] {
            _ = try await pieces(tts.stream(text))
        }
        // The text goes on after a NUL, where C would end it.
        let fresh = try await BokbokTTS(pico())
        #expect(try await pieces(fresh.stream("Hello\u{0} there.")) == speakWithTheCApi("Hello there."))

        // The same with an accent after the NUL: Foundation's search does not find such a NUL.
        let text = "Hello\u{0}\u{301} there my friend."
        let whole = try await pieces(tts.stream("Hello\u{301} there my friend.")).joined().count
        #expect(try await abs(pieces(tts.stream(text)).joined().count - whole) < whole / 5)
    }

    @Test func badInput() async throws {
        let tts = try await BokbokTTS(pico())
        await #expect(throws: BokbokError.unknownVoice("nobody")) {
            try await pieces(tts.stream("Hello there.", voice: "nobody"))
        }
        for speed: Float in [0.69, 4.01, .nan] {
            await #expect {
                try await pieces(tts.stream("Hello there.", speed: speed))
            } throws: { error in
                guard case .speedOutOfRange(let value)? = error as? BokbokError else { return false }
                return value == speed || value.isNaN && speed.isNaN
            }
        }
        for speed: Float in [0.7, 4] {
            #expect(try await !pieces(tts.stream("Hello there.", voice: "ELEANOR", speed: speed)).isEmpty)
        }
    }

    @Test func missingAndDamagedModels() async throws {
        // The name shows that paths survive the way through a URL to C.
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("Kätzchen 🙂 %20 \(UUID())")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let files = BokbokModelFiles(url: folder.appendingPathComponent("pico"))
        for name in ["pico.ktw", "en_frontend.ktf"] {
            try FileManager.default.createSymbolicLink(
                at: folder.appendingPathComponent(name), withDestinationURL: models().appendingPathComponent(name))
        }
        await #expect(throws: BokbokError.modelMissing(file: "pico_en.ktv")) { try await BokbokTTS(files) }

        try FileManager.default.createSymbolicLink(
            at: folder.appendingPathComponent("pico_en.ktv"),
            withDestinationURL: models().appendingPathComponent("pico_en.ktv"))
        try FileManager.default.removeItem(at: folder.appendingPathComponent("pico.ktw"))
        try Data(count: 100).write(to: folder.appendingPathComponent("pico.ktw"))
        await #expect(throws: BokbokError.modelDamaged("pico.ktw: not a KTW1 file")) { try await BokbokTTS(files) }
    }

    /// The files may be good: whoever takes this for damage deletes them, and downloads them again.
    @Test func systemErrorsAreNotDamage() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        for name in ["pico.ktw", "pico_en.ktv", "en_frontend.ktf"] {
            try FileManager.default.copyItem(
                at: models().appendingPathComponent(name).resolvingSymlinksInPath(),
                to: folder.appendingPathComponent(name))
        }
        for name in ["pico.ktw", "pico_en.ktv", "en_frontend.ktf"] {
            let path = folder.appendingPathComponent(name).path
            try #require(chmod(path, 0) == 0)
            await #expect(throws: BokbokError.engine("\(name): Permission denied (os error 13)")) {
                try await BokbokTTS(BokbokModelFiles(url: folder.appendingPathComponent("pico")))
            }
            try #require(chmod(path, 0o600) == 0)
        }

        var limit = rlimit()
        try #require(getrlimit(RLIMIT_NOFILE, &limit) == 0)
        var none = rlimit(rlim_cur: 0, rlim_max: limit.rlim_max)
        try #require(setrlimit(RLIMIT_NOFILE, &none) == 0)
        defer { setrlimit(RLIMIT_NOFILE, &limit) }
        await #expect(throws: BokbokError.engine("en_frontend.ktf: Too many open files (os error 24)")) {
            try await BokbokTTS(pico())
        }
    }

    /// Otherwise the path of a web address would be looked for on the device.
    @Test func onlyFileURLs() async throws {
        let url = try #require(URL(string: "https://example.com/a/nano"))
        await #expect(throws: BokbokError.engine("https://example.com/a/nano is not a file URL")) {
            try await BokbokTTS(BokbokModelFiles(url: url))
        }
    }

    @Test func equalPlaces() {
        let relative = URL(filePath: "nano", relativeTo: URL(filePath: "/a/", directoryHint: .isDirectory))
        #expect(BokbokModelFiles(url: relative) == BokbokModelFiles(url: URL(filePath: "/a/nano")))
    }

    @Test func kindsOfErrors() {
        let files = BokbokModelFiles(url: URL(filePath: "/a: b/nano"))
        for (message, kind, error) in [
            ("/a: b/nano.ktw: not a KTW1 file", BB_ERROR_DAMAGED_FILE,
                BokbokError.modelDamaged("nano.ktw: not a KTW1 file")),
            ("/a: b/nano.ktw: the model made no valid sound", BB_ERROR_DAMAGED_FILE,
                .modelDamaged("nano.ktw: the model made no valid sound")),
            ("/a: b/nano_en.ktv: bad voices header", BB_ERROR_DAMAGED_FILE,
                .modelDamaged("nano_en.ktv: bad voices header")),
            // The kind decides, not the words.
            ("something new", BB_ERROR_DAMAGED_FILE, .modelDamaged("something new")),
            ("/a: b/nano.ktw: something new", BB_ERROR_FILE, .engine("nano.ktw: something new")),
            ("/a: b/nano.ktw: Cannot allocate memory (os error 12)", BB_ERROR_FILE,
                .engine("nano.ktw: Cannot allocate memory (os error 12)")),
            ("cannot start a worker thread: Resource temporarily unavailable (os error 35)", BB_ERROR_OTHER,
                .engine("cannot start a worker thread: Resource temporarily unavailable (os error 35)")),
        ] {
            #expect(files.error(message, kind: kind) == error)
        }
    }

    /// The C API begins its messages with it.
    @Test func messagesWithoutTheNameOfTheLibrary() {
        #expect(bb_tts_open(nil, 1) == nil)
        let whole = String(cString: bb_last_error())
        #expect(whole.hasPrefix("bokbok: "))
        #expect("bokbok: \(lastError())" == whole)
    }

    /// As after a disk error. The model opens, and the damage shows only with the first piece.
    @Test func damageThatShowsOnlyInSpeech() async throws {
        let files = try damagedPico("pico.ktw") { data in
            let half = data.count / 2
            data.replaceSubrange(half..., with: Data(count: data.count - half))
        }
        defer { try? FileManager.default.removeItem(at: files.url.deletingLastPathComponent()) }
        let damaged = BokbokError.modelDamaged("pico.ktw: the model made no valid sound")
        let tts = try await BokbokTTS(files)
        var stream = tts.stream("Hello there.").makeAsyncIterator()
        await #expect(throws: damaged) { try await stream.next() }
        #expect(try await stream.next() == nil)
        await #expect(throws: damaged) { try await tts.speak("Hello there.") }
        // For the user, and true of speaking as well as of opening.
        #expect(damaged.localizedDescription
            == "The model is damaged: pico.ktw: the model made no valid sound")
    }

    /// The numbers at the end are none.
    @Test func damagedVoices() async throws {
        let files = try damagedPico("pico_en.ktv") {
            $0.replaceSubrange(($0.count - 4)..., with: Data(repeating: 0xFF, count: 4))
        }
        defer { try? FileManager.default.removeItem(at: files.url.deletingLastPathComponent()) }
        await #expect {
            try await BokbokTTS(files)
        } throws: { error in
            guard case .modelDamaged(let message)? = error as? BokbokError else { return false }
            return message.hasPrefix("pico_en.ktv: ")
        }
    }

    @Test func emptyFilesAreDamaged() async throws {
        for (name, reason) in [
            ("pico.ktw", "the file is empty"), ("pico_en.ktv", "not a .ktv file"),
            ("en_frontend.ktf", "the file is empty"),
        ] {
            let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: folder) }
            for other in ["pico.ktw", "pico_en.ktv", "en_frontend.ktf"] where other != name {
                try FileManager.default.createSymbolicLink(
                    at: folder.appendingPathComponent(other),
                    withDestinationURL: models().appendingPathComponent(other))
            }
            try Data().write(to: folder.appendingPathComponent(name))
            await #expect(throws: BokbokError.modelDamaged("\(name): \(reason)")) {
                try await BokbokTTS(BokbokModelFiles(url: folder.appendingPathComponent("pico")))
            }
        }
    }

    @Test func twoEngines() async throws {
        let (one, two) = (try await BokbokTTS(pico()), try await BokbokTTS(pico()))
        async let first = pieces(one.stream(text))
        async let second = pieces(two.stream("Hello there."))
        #expect(try await first == speakWithTheCApi(text))
        #expect(try await second == speakWithTheCApi("Hello there."))

        one.close()
        let third = try await BokbokTTS(pico())
        #expect(try await !pieces(two.stream("Hello there.")).isEmpty)
        #expect(try await pieces(third.stream("Hello there.")) == speakWithTheCApi("Hello there."))
    }

    /// The large models, from the real files.
    @Test(arguments: [(BokbokModel.mini, 11, "eleanor"), (.kokoro, 28, "af_heart")])
    func speaksWithTheLargeModels(_ model: BokbokModel, voices: Int, first: String) async throws {
        let tts = try await BokbokTTS(BokbokModelFiles(url: models().appendingPathComponent(model.rawValue)))
        #expect(tts.voices.count == voices)
        #expect(tts.voices.first == first)
        let text = "🙂 It cost $5, and the cafe\u{301} was full."
        var (samples, words) = ([Float](), [SpokenWord]())
        for try await piece in tts.stream(text) {
            samples += piece.samples
            words += piece.words
        }
        #expect(samples.count > BokbokTTS.sampleRate)
        #expect(samples.contains { abs($0) > 0.05 })
        // Kokoro's own way to read text reports "$5," as one word.
        let price = model == .kokoro ? ["$5,"] : ["five", "dollars"]
        let sources = ["It", "cost"] + price.map { _ in "$5," } + ["and", "the", "cafe\u{301}", "was", "full."]
        #expect(words.map { Array(text[$0.source].utf8) } == sources.map { Array($0.utf8) })
        #expect(words.dropFirst(2).prefix(price.count).map(\.text) == price)
        #expect(words.allSatisfy { $0.start < $0.end && $0.end <= .samples(samples.count) })
        #expect(zip(words, words.dropFirst()).allSatisfy { $0.start < $1.start })
    }

    /// In the package's API this is a matter of a `for` loop on the main actor, which has to compile too.
    @MainActor @Test func speaksFromTheMainActor() async throws {
        var samples = 0
        for try await piece in try await BokbokTTS(pico()).stream("Hello there.") { samples += piece.samples.count }
        #expect(samples > BokbokTTS.sampleRate / 2)
    }

    @Test func licences() {
        #expect(BokbokTTS.licences.contains("Apache License"))
    }

    // MARK: Words

    @Test func sameWordsAsTheCApi() async throws {
        let text = "It cost $5, and the café was full."
        let tts = try await BokbokTTS(pico())
        var words: [SpokenWord] = []
        for try await piece in tts.stream(text) { words += piece.words }
        #expect(words == (try wordsOfTheCApi(text)))
        #expect(words.map(\.text) == ["It", "cost", "five", "dollars", "and", "the", "café", "was", "full."])
        #expect(words.map { String(text[$0.source]) }
            == ["It", "cost", "$5,", "$5,", "and", "the", "café", "was", "full."])
    }

    /// Characters of 1 to 4 bytes, accents of their own, a family that is one character, and NULs, which are not sent.
    @Test(arguments: ["", "\u{0}"]) func placesInOddTexts(_ extra: String) async throws {
        let text = "🙂 Hello \(extra)cafe\u{301} — 👩‍👩‍👧 it\(extra) cost\(extra) $5 for “Zoë” 🇬🇧 and\r\nme."
        // As it comes from Objective-C too: its indices count differently.
        for text in [text, NSString(string: text) as String] {
            let tts = try await BokbokTTS(pico())
            var words: [SpokenWord] = []
            for try await piece in tts.stream(text) { words += piece.words }
            // By scalar, since a word may begin or end within what Swift takes for one character.
            let sources = words.map { word in
                String(text.unicodeScalars[word.source].filter { $0 != "\u{0}" })
            }
            // By their bytes, since an accent of its own is otherwise equal to a letter with one. The library counts
            // the dash and the family to the word before them.
            let expected = ["Hello", "cafe\u{301} — 👩‍👩‍👧", "it", "cost", "$5", "$5", "for", "“Zoë”", "and", "me."]
            #expect(sources.map { Array($0.utf8) } == expected.map { Array($0.utf8) })
            #expect(words.filter { text[$0.source].contains("$5") }.map(\.text) == ["five", "dollars"])
        }
    }

    /// Against the plain way: the place of each byte, one by one.
    @Test func placesOfBytes() {
        let lone = String(utf16CodeUnits: [0x61, 0xD800, 0x62, 0xDC00], count: 4)
        let bridged = NSString(characters: [0x61, 0xD800, 0x62, 0xDC00] as [unichar], length: 4) as String
        for text in ["", "abc", "\u{0}a\u{0}\u{0}é\u{0}", "🙂e\u{301}\u{0}\u{301}\r\n👩‍👩‍👧z", lone, bridged] {
            var (starts, ends): ([String.Index], [String.Index]) = ([], [])
            for index in text.unicodeScalars.indices where text.unicodeScalars[index] != "\u{0}" {
                let bytes = text.unicodeScalars[index].utf8.count
                starts += Array(repeating: index, count: bytes)
                ends += Array(repeating: text.unicodeScalars.index(after: index), count: bytes)
            }
            var sent = SentText(text)
            #expect(sent.bytes.utf8.count == starts.count)
            #expect(!sent.bytes.utf8.contains(0))
            // In order, as words come, and then from the back.
            let ranges = starts.indices.flatMap { from in (from..<starts.count).map { from..<($0 + 1) } }
            for range in ranges + ranges.reversed() {
                #expect(sent.source(of: range) == starts[range.lowerBound]..<ends[range.upperBound - 1])
            }
            // Never outside, whatever comes.
            #expect(sent.source(of: starts.count..<starts.count + 9).upperBound == text.endIndex)
        }
    }

    @Test func timesGoOnAcrossPieces() async throws {
        let tts = try await BokbokTTS(pico())
        var words: [SpokenWord] = []
        var (samples, pieces) = (0, 0)
        for try await piece in tts.stream(text) {
            let whole = Duration.samples(samples)...Duration.samples(samples + piece.samples.count)
            #expect(!piece.words.isEmpty)
            #expect(piece.words.allSatisfy { whole.contains($0.start) && whole.contains($0.end) && $0.start < $0.end })
            words += piece.words
            samples += piece.samples.count
            pieces += 1
        }
        #expect(pieces >= 4)
        #expect(words.map { String(text[$0.source]) } == text.split(separator: " ").map(String.init))
        #expect(zip(words, words.dropFirst()).allSatisfy {
            $0.start < $1.start && $0.source.upperBound < $1.source.lowerBound
        })
    }

    /// It is in both pieces, and `onWord` tells of both parts.
    @Test func aWordTooLongForOnePiece() async throws {
        let word = String(repeating: "W", count: 79)
        let text = "One \(word) more."
        let tts = try await BokbokTTS(pico())
        var pieces: [SpeechPiece] = []
        for try await piece in tts.stream(text) { pieces.append(piece) }
        #expect(pieces.map { $0.words.map { String(text[$0.source]) } } == [["One"], [word], [word, "more."]])
        let parts = pieces.flatMap(\.words).filter { $0.text == word }
        try #require(parts.count == 2)
        #expect(parts[0].end <= parts[1].start)
    }

    // MARK: Helpers

    /// Pico in a folder of its own, with changes in one file.
    private func damagedPico(_ name: String, _ change: (inout Data) -> Void) throws -> BokbokModelFiles {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for other in ["pico.ktw", "pico_en.ktv", "en_frontend.ktf"] where other != name {
            try FileManager.default.createSymbolicLink(
                at: folder.appendingPathComponent(other), withDestinationURL: models().appendingPathComponent(other))
        }
        var data = try Data(contentsOf: models().appendingPathComponent(name))
        change(&data)
        try data.write(to: folder.appendingPathComponent(name))
        return BokbokModelFiles(url: folder.appendingPathComponent("pico"))
    }

    /// A task that reads `slowText`, has its first piece and is computing the second.
    private func computing(_ tts: BokbokTTS) async throws -> Task<Void, any Error> {
        let (started, signal) = AsyncStream.makeStream(of: Void.self)
        let task = Task {
            defer { signal.finish() }
            for try await _ in tts.stream(slowText) { signal.yield() }
        }
        for await _ in started { break }
        try await Task.sleep(for: .milliseconds(20))
        return task
    }

    private func pieces(_ stream: SpeechStream) async throws -> [[Float]] {
        var pieces: [[Float]] = []
        for try await piece in stream { pieces.append(piece.samples) }
        return pieces
    }
} }

/// For answers that must not wait for anything: generous, because a Mac can be busy. What they could wait for takes
/// 1.5 s or longer.
let atOnce = Duration.milliseconds(500)

/// The second piece of `slowText` takes this engine 2 s on an M5. The first is short.
func openSlow(
    interruptions: InterruptionBehavior = .stop,
    makeOutput: @escaping @Sendable () -> any AudioOutput = { Player(managesAudioSession: true) }
) async throws -> BokbokTTS {
    let mini = BokbokModelFiles(url: models().appendingPathComponent("mini"))
    return try await BokbokTTS(mini, threads: 1, interruptions: interruptions, makeOutput: makeOutput)
}

let slowText = "One \(String(repeating: "W", count: 79)) more."

/// The folder with the model files.
func models() -> URL {
    if let folder = ProcessInfo.processInfo.environment["BB_MODELS"] { return URL(fileURLWithPath: folder) }
    return URL(fileURLWithPath: #filePath).appendingPathComponent("../../../../models").standardizedFileURL
}

func pico() -> BokbokModelFiles {
    BokbokModelFiles(url: models().appendingPathComponent("pico"))
}

/// The pieces of a text from a new engine, without the package.
func speakWithTheCApi(_ text: String) throws -> [[Float]] {
    let tts = try #require(bb_tts_open(pico().url.path, 2), "\(String(cString: bb_last_error()))")
    defer { bb_tts_free(tts) }
    try #require(bb_tts_start(tts, text, nil, 1) == 0)
    var pieces: [[Float]] = []
    var samples: UnsafePointer<Float>?
    var count: Int64 = 0
    while bb_tts_next(tts, &samples, &count) > 0 {
        pieces.append(Array(UnsafeBufferPointer(start: samples, count: Int(count))))
    }
    try #require(String(cString: bb_last_error()).isEmpty)
    return pieces
}

/// The words of a text of one piece from a new engine, without the package.
private func wordsOfTheCApi(_ text: String) throws -> [SpokenWord] {
    let tts = try #require(bb_tts_open(pico().url.path, 2))
    defer { bb_tts_free(tts) }
    try #require(bb_tts_start(tts, text, nil, 1) == 0)
    try #require(bb_tts_next(tts, nil, nil) > 0)
    var count: Int32 = 0
    let words = bb_tts_words(tts, &count)
    let utf8 = text.utf8
    return UnsafeBufferPointer(start: words, count: Int(count)).map { word in
        SpokenWord(
            text: String(cString: word.text),
            source: utf8.index(utf8.startIndex, offsetBy: Int(word.text_start))
                ..< utf8.index(utf8.startIndex, offsetBy: Int(word.text_end)),
            start: .samples(Int(word.start)), end: .samples(Int(word.end)))
    }
}
