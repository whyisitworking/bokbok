#if os(macOS)
import Foundation
import Testing
@testable import Kit

nonisolated private let models = (try? String(contentsOf: URL.homeDirectory.appending(path: ".config/bokbok/models"), encoding: .utf8))
    .map { URL(filePath: $0.trimmingCharacters(in: .whitespacesAndNewlines)) }

@Suite(.enabled(if: models != nil)) struct EngineTests {
    @Test func `speaks, with the words in their places`() async throws {
        let engines = LibraryEngines(pico: models)
        let text = "Hello 🙂 there. It costs $5, she said. Good night."
        let source = try await engines.engine(for: .standard, options: EngineOptions()).speak(text, voice: .standard, speed: 1)
        var samples = 0, words: [Word] = []
        while let piece = try await source.next() {
            samples += piece.samples.count
            words += piece.words
        }
        #expect((48_000...240_000).contains(samples))
        #expect(words.first.map { text.part($0.source) } == "Hello")
        #expect(words.contains { text.part($0.source).hasPrefix("night") })
        #expect(words.map(\.start) == words.map(\.start).sorted() && words.last!.end <= samples)
        await engines.close()
    }
    @Test func `a newer text ends the one before`() async throws {
        let engines = LibraryEngines(pico: models)
        let engine = try await engines.engine(for: .standard, options: EngineOptions())
        let first = engine.speak(String(repeating: "One more sentence. ", count: 50), voice: .standard, speed: 1)
        _ = try await first.next()
        _ = try await engine.speak("Hi.", voice: .standard, speed: 1).next()
        await #expect(throws: EngineFault.replaced) { while try await first.next() != nil {} }
    }
}
#endif
