import Foundation

nonisolated public enum Method: String, CaseIterable, Codable, Sendable { case fast, balanced, original }

/// What the person chose under Advanced. Both are for Chatterbox only.
nonisolated public struct EngineOptions: Equatable, Codable, Sendable {
    public var method = Method.balanced
    public var watermark = true
    public init() {}
}

nonisolated public let sampleRate = 24_000

/// A word and where it is. In a ``Piece``: `source` in the text that was given, `start` and `end` in samples from the
/// beginning of the stream. In a ``MadeSound``: `source` in the whole text, `start` and `end` from the beginning of its sentence.
nonisolated public struct Word: Equatable, Sendable {
    public var source: Range<Int>
    public var start: Int
    public var end: Int
    public init(_ source: Range<Int>, _ start: Int, _ end: Int) { (self.source, self.start, self.end) = (source, start, end) }
}

/// Speech, 24 kHz, one channel, -1 to 1.
nonisolated public struct Piece: Sendable {
    public var samples: [Float]
    public var words: [Word]
    public init(_ samples: [Float], _ words: [Word]) { (self.samples, self.words) = (samples, words) }
}

nonisolated public enum EngineFault: Error, Equatable {
    /// Its files are not there.
    case missing
    /// Its files are broken.
    case damaged
    /// Something else speaks with the engine now, or it was closed. Not an error for the person.
    case replaced
    /// This device cannot run it.
    case unsupported
    /// Anything else, such as too little memory.
    case other
}

/// A text that is being made into speech. The next piece is computed when it is asked for.
public protocol PieceSource: AnyObject {
    /// Nil at the end. Throws only ``EngineFault`` and `CancellationError`.
    func next() async throws -> Piece?
}

public protocol SpeechEngine: AnyObject {
    /// A newer call ends this one, whose `next` then throws ``EngineFault/replaced``.
    func speak(_ text: String, voice: Voice, speed: Double) -> any PieceSource
}

/// One engine is open at a time.
public protocol Engines: AnyObject {
    /// The engine for this voice, opened if needed. Closes another one first. Throws ``EngineFault``.
    func engine(for voice: Voice, options: EngineOptions) async throws -> any SpeechEngine
    /// Before the files of a model are deleted, and before a voice is made.
    func close() async
    /// Before an own voice is deleted: also what the library has computed of it goes.
    func forget(_ voice: Voice) async
}

/// Short sounds besides the player: samples of voices, a recording, a saved file. A new one ends the one before.
public protocol Previews: AnyObject {
    /// The key of what is heard now: a ``Voice/key``, or what was given as `key`.
    var playing: Live<String?> { get }
    /// The sample inside the app for a voice that comes with a model. For mixes and own voices, the engine speaks.
    func hear(_ voice: Voice, options: EngineOptions)
    /// An own voice says this text.
    func hear(_ voice: Voice, saying text: String, options: EngineOptions)
    func hear(key: String, samples: [Float], sampleRate: Int)
    func hear(key: String, file: URL)
    func stop()
}

nonisolated public let recordingRate = 48_000
nonisolated public let longestRecording = 30

/// Records into memory only: whoever has a recording can speak with that voice.
public protocol Microphone: AnyObject {
    /// Asks the person the first time. False if it is not allowed.
    func isAllowed() async -> Bool
    /// Until `stop`, at most 30 seconds. 48 kHz, one channel, -1 to 1. Nil if there was no sound.
    func record(_ onSeconds: @escaping (Double) -> Void) async -> [Float]?
    func stop()
}

nonisolated extension Range<Int> {
    public func moved(by distance: Int) -> Range<Int> { lowerBound + distance..<upperBound + distance }
}
