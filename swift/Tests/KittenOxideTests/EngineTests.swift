import CKittenOxide
import Foundation
import Testing
@testable import KittenOxide

/// One test at a time in all suites, because some of them measure time.
@Suite(.serialized) enum AllTests {}

extension AllTests { @Suite struct EngineTests {
    /// At least 4 pieces.
    let text = String(repeating: "One more sentence about the kitten and the moon. ", count: 40)

    /// For answers that must not wait for the piece that is being computed. The rest of that takes far longer.
    let answerLimit = Duration.milliseconds(50)

    @Test func sameSamplesAsTheCApi() async throws {
        let tts = try await KittenTTS(pico())
        #expect(try await pieces(tts.stream("Hello there.")) == speakWithTheCApi("Hello there."))
    }

    @Test func voicesStartWithTheDefault() async throws {
        // Two engines, since the noise in the voice moves on with every piece of an engine.
        let (tts, other) = (try await KittenTTS(pico()), try await KittenTTS(pico()))
        #expect(tts.voices.count == 4)
        let byDefault = try await pieces(tts.stream("Hello there."))
        #expect(try await pieces(other.stream("Hello there.", voice: other.voices[0])) == byDefault)
    }

    @Test func computesOnlyOnDemand() async throws {
        let expected = try speakWithTheCApi(text)
        try #require(expected.count >= 4)
        let tts = try await KittenTTS(pico())
        var stream = tts.stream(text).makeAsyncIterator()
        #expect(try await stream.next() == expected[0])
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
        let tts = try await KittenTTS(pico())
        var first = tts.stream(text).makeAsyncIterator()
        #expect(try await first.next() != nil)
        #expect(try await !pieces(tts.stream("Hello there.")).isEmpty)
        await #expect(throws: KittenError.interrupted) { try await first.next() }
        #expect(try await first.next() == nil)
    }

    @Test func newestWinsWhileComputing() async throws {
        let tts = try await KittenTTS(pico())
        let first = try await computing(tts)
        let start = ContinuousClock.now
        async let second = pieces(tts.stream("Hello there."))
        await #expect(throws: KittenError.interrupted) { try await first.value }
        #expect(ContinuousClock.now - start < answerLimit)
        #expect(try await !second.isEmpty)
    }

    @Test func abandonedStreamDoesNotBlock() async throws {
        let tts = try await KittenTTS(pico())
        for try await _ in tts.stream(text) { break }
        #expect(try await !pieces(tts.stream("Hello there.")).isEmpty)
    }

    @Test func cancelEndsWithCancellation() async throws {
        let tts = try await KittenTTS(pico())
        let speech = try await computing(tts)
        let start = ContinuousClock.now
        speech.cancel()
        await #expect(throws: CancellationError.self) { try await speech.value }
        #expect(ContinuousClock.now - start < answerLimit)
        #expect(try await !pieces(tts.stream("Hello there.")).isEmpty)
    }

    @Test func closeReturnsAtOnce() async throws {
        let tts = try await KittenTTS(pico())
        let speech = try await computing(tts)
        let start = ContinuousClock.now
        tts.close()
        #expect(ContinuousClock.now - start < .milliseconds(50))
        await #expect(throws: KittenError.closed) { try await speech.value }
        await #expect(throws: KittenError.closed) { try await pieces(tts.stream("Hello there.")) }
        tts.close()
    }

    @Test func oddTexts() async throws {
        let tts = try await KittenTTS(pico())
        #expect(try await pieces(tts.stream("")).isEmpty)
        for text in [" \n", "...", "🙂", "a\u{0}b"] {
            _ = try await pieces(tts.stream(text))
        }
        // The text goes on after a NUL, where C would end it.
        let fresh = try await KittenTTS(pico())
        #expect(try await pieces(fresh.stream("Hello\u{0} there.")) == speakWithTheCApi("Hello there."))

        // The same with an accent after the NUL: Foundation's search does not find such a NUL.
        let text = "Hello\u{0}\u{301} there my friend."
        let whole = try await pieces(tts.stream("Hello\u{301} there my friend.")).joined().count
        #expect(try await abs(pieces(tts.stream(text)).joined().count - whole) < whole / 5)
    }

    @Test func badInput() async throws {
        let tts = try await KittenTTS(pico())
        await #expect(throws: KittenError.unknownVoice("nobody")) {
            try await pieces(tts.stream("Hello there.", voice: "nobody"))
        }
        for speed: Float in [0.49, 4.01, .nan] {
            await #expect {
                try await pieces(tts.stream("Hello there.", speed: speed))
            } throws: { error in
                guard case .speedOutOfRange(let value)? = error as? KittenError else { return false }
                return value == speed || value.isNaN && speed.isNaN
            }
        }
        #expect(try await !pieces(tts.stream("Hello there.", voice: "ELEANOR")).isEmpty)
    }

    @Test func missingAndDamagedModels() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let files = KittenModelFiles(path: folder.appendingPathComponent("pico").path)
        for name in ["pico.ktw", "en_frontend.ktf"] {
            try FileManager.default.createSymbolicLink(
                at: folder.appendingPathComponent(name), withDestinationURL: models().appendingPathComponent(name))
        }
        await #expect(throws: KittenError.modelMissing(file: "pico_en.ktv")) { try await KittenTTS(files) }

        try FileManager.default.createSymbolicLink(
            at: folder.appendingPathComponent("pico_en.ktv"),
            withDestinationURL: models().appendingPathComponent("pico_en.ktv"))
        try FileManager.default.removeItem(at: folder.appendingPathComponent("pico.ktw"))
        try Data(count: 100).write(to: folder.appendingPathComponent("pico.ktw"))
        await #expect {
            try await KittenTTS(files)
        } throws: { error in
            guard case .modelDamaged(let message)? = error as? KittenError else { return false }
            return message.contains("pico.ktw")
        }
    }

    @Test func twoEngines() async throws {
        let (one, two) = (try await KittenTTS(pico()), try await KittenTTS(pico()))
        async let first = pieces(one.stream(text))
        async let second = pieces(two.stream("Hello there."))
        #expect(try await first == speakWithTheCApi(text))
        #expect(try await second == speakWithTheCApi("Hello there."))

        one.close()
        let third = try await KittenTTS(pico())
        #expect(try await !pieces(two.stream("Hello there.")).isEmpty)
        #expect(try await pieces(third.stream("Hello there.")) == speakWithTheCApi("Hello there."))
    }

    /// In the package's API this is a matter of a `for` loop on the main actor, which has to compile too.
    @MainActor @Test func speaksFromTheMainActor() async throws {
        var samples = 0
        for try await piece in try await KittenTTS(pico()).stream("Hello there.") { samples += piece.count }
        #expect(samples > KittenTTS.sampleRate / 2)
    }

    @Test func licences() {
        #expect(KittenTTS.licences.contains("Apache License"))
    }

    // MARK: Helpers

    /// A task that reads `text`, has its first piece and is computing the second.
    private func computing(_ tts: KittenTTS) async throws -> Task<Void, any Error> {
        let (started, signal) = AsyncStream.makeStream(of: Void.self)
        let text = text
        let task = Task {
            defer { signal.finish() }
            for try await _ in tts.stream(text) { signal.yield() }
        }
        for await _ in started { break }
        try await Task.sleep(for: .milliseconds(20))
        return task
    }

    private func pieces(_ stream: SpeechStream) async throws -> [[Float]] {
        var pieces: [[Float]] = []
        for try await piece in stream { pieces.append(piece) }
        return pieces
    }
} }

/// The folder with the model files.
func models() -> URL {
    if let folder = ProcessInfo.processInfo.environment["KT_MODELS"] { return URL(fileURLWithPath: folder) }
    return URL(fileURLWithPath: #filePath).appendingPathComponent("../../../../engine/models").standardizedFileURL
}

func pico() -> KittenModelFiles {
    KittenModelFiles(path: models().appendingPathComponent("pico").path)
}

/// The pieces of a text from a new engine, without the package.
func speakWithTheCApi(_ text: String) throws -> [[Float]] {
    let tts = try #require(kt_tts_open(pico().path, 2), "\(String(cString: kt_last_error()))")
    defer { kt_tts_free(tts) }
    try #require(kt_tts_start(tts, text, nil, 1) == 0)
    var pieces: [[Float]] = []
    var samples: UnsafePointer<Float>?
    var count: Int64 = 0
    while kt_tts_next(tts, &samples, &count) > 0 {
        pieces.append(Array(UnsafeBufferPointer(start: samples, count: Int(count))))
    }
    try #require(String(cString: kt_last_error()).isEmpty)
    return pieces
}
