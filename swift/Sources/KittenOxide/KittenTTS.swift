import Foundation

/// Turns English text into speech, on the device.
///
/// ```swift
/// let tts = try await KittenTTS(KittenModelFiles(path: "/some/folder/nano"))
/// for try await samples in tts.stream("Hello there.") { play(samples) }
/// ```
///
/// It says one text at a time: a new one ends the current one. To speak two at once, open two.
public final class KittenTTS: Sendable {
    /// The trade between speed and fidelity. On Apple devices the exact mode is the fastest, so all three run as
    /// that one.
    public enum Precision: Sendable {
        /// Everything in 32-bit floating point.
        case exact
        /// The heaviest part in 16-bit floating point.
        case halfPrecision
        /// The fastest that the processor supports.
        case fast
    }

    /// Samples per second. The sound is mono.
    public static let sampleRate = 24_000

    /// The licences of the library and of what it is made from. An app has to show them, for example on a screen of its
    /// settings.
    public static let licences: String = {
        guard let url = Bundle.module.url(forResource: "licences", withExtension: "txt"),
              let text = try? String(contentsOf: url, encoding: .utf8)
        else { preconditionFailure("KittenOxide's resources are missing from the app") }
        return text
    }()

    /// The names of the voices. The first is the default.
    public let voices: [String]

    let engine: Engine

    /// Opens a model.
    ///
    /// - Parameters:
    ///   - files: Where the model is.
    ///   - threads: How many threads compute, 1 to 64. As many as there are fast cores is best: iPhones have two.
    ///   - precision: The trade between speed and fidelity.
    /// - Throws: ``KittenError/modelMissing(file:)`` or ``KittenError/modelDamaged(_:)``.
    public init(_ files: KittenModelFiles, threads: Int = 2, precision: Precision = .exact) async throws {
        engine = try await Engine.open(files, threads: threads, precision: precision)
        voices = engine.voices
    }

    /// Speaks a text of any length, piece by piece. A piece usually lasts up to 20 seconds, and is computed when it is
    /// asked for. Played one right after another, the pieces are the whole speech.
    ///
    /// The speech begins with the first step of the loop, and the loop is also what throws: ``KittenError`` for a voice
    /// or speed that does not exist, ``KittenError/interrupted`` when a newer text takes over, ``KittenError/closed``
    /// after ``close()``, and `CancellationError` when the task is cancelled. A request with an unknown voice or a
    /// wrong speed does not end the current speech.
    ///
    /// - Parameters:
    ///   - text: What to say. Text with nothing to say gives no pieces, or silence.
    ///   - voice: One of ``voices``, in upper or lower case, or nil for the first.
    ///   - speed: 0.5 to 4. 1 is normal.
    public func stream(_ text: String, voice: String? = nil, speed: Float = 1) -> SpeechStream {
        SpeechStream(engine: engine, text: text, voice: voice, speed: speed)
    }

    /// Ends the current speech and frees the memory. Returns at once: a piece that is being computed finishes in the
    /// background. Without this, the same happens once neither the engine nor a stream of it is in use.
    public func close() {
        engine.close()
    }
}

/// Pieces of speech: 24 kHz mono samples in -1 to 1. Made by ``KittenTTS/stream(_:voice:speed:)``. Each loop over it
/// speaks the text anew.
public struct SpeechStream: AsyncSequence, Sendable {
    public typealias Element = [Float]

    let engine: Engine
    let text: String
    let voice: String?
    let speed: Float

    public func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(stream: self)
    }

    public struct AsyncIterator: AsyncIteratorProtocol {
        let stream: SpeechStream
        /// The engine's number of this speech, from the first step on.
        private(set) var request: Int?
        private var over = false

        init(stream: SpeechStream) {
            self.stream = stream
        }

        /// Computes the next piece. Returns nil at the end and after an error.
        public mutating func next() async throws -> [Float]? {
            if over { return nil }
            over = true // unless there is another piece
            if request == nil {
                request = try await stream.engine.begin(text: stream.text, voice: stream.voice, speed: stream.speed)
            }
            guard let request, let piece = try await stream.engine.next(request) else { return nil }
            over = false
            return piece.samples
        }
    }
}
