import Foundation

nonisolated public enum OwnProblem: Equatable, Sendable { case tooShort(seconds: Int), noSound, noVoice }

nonisolated public enum OwnStep: Equatable, Sendable {
    case start
    case read(OwnProblem?)
    case recording(seconds: Double)
    case listen(seconds: Double)
    /// `held` is the download that keeps it from going on. Nil while one is running.
    case downloading(received: Int64, total: Int64, held: Download?)
    case making(name: String)
    case ready(Voice)
}

/// From the recording to the voice. The recording is in memory only, and only until there is a voice.
public final class OwnVoiceMaker {
    public let step = Live(OwnStep.start)
    public internal(set) var recording: [Float]?

    /// `make` closes the engines and computes the voice into a file; see ``makeOwnVoice(engines:)``.
    public init(
        microphone: any Microphone, downloads: any Downloads, shelf: any VoiceShelf,
        make: @escaping (_ samples: [Float], _ name: String, _ file: URL) async throws -> Void,
        now: @escaping () -> Date = Date.init
    ) { fatalError("Task 5") }

    /// Of Chatterbox and the voice maker.
    public var missing: [Download] { fatalError("Task 5") }
    /// To the page with the text. The downloads are started by ``PageModel/get(_:voice:)``.
    public func start() { fatalError("Task 5") }
    public func record() { fatalError("Task 5") }
    public func stop() { fatalError("Task 5") }
    /// Waits for the downloads first.
    public func make(_ name: String) { fatalError("Task 5") }
    /// Back to the start. Forgets the recording, and a voice that is being made.
    public func leave() { fatalError("Task 5") }
}

/// Only with Chatterbox and the voice maker downloaded. The engine is closed first, to have its memory.
public func makeOwnVoice(engines: any Engines) -> ([Float], String, URL) async throws -> Void { fatalError("Task 5") }
