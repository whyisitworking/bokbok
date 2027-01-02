import Bokbok
import Foundation

/// A model of either engine.
enum DemoModel: Hashable {
    case bokbok(BokbokModel)
    case chatterbox(ChatterboxModel)

    /// Without those that this device cannot run.
    static let all: [DemoModel] = [.bokbok(.pico), .bokbok(.nano), .bokbok(.mini), .bokbok(.kokoro)]
        + (ChatterboxTTS.isSupported ? [.chatterbox(.nano)] : [])

    /// To remember it by.
    var id: String {
        switch self {
        case .bokbok(let model): model.rawValue
        case .chatterbox(let model): "chatterbox_\(model.rawValue)"
        }
    }

    var name: String {
        switch self {
        case .bokbok(.kokoro): "Kokoro"
        case .bokbok(let model): "KittenTTS \(model.rawValue)"
        case .chatterbox: "Chatterbox Nano"
        }
    }

    var voices: [BokbokVoice] {
        switch self {
        case .bokbok(let model): model.voices
        case .chatterbox(let model): model.voices
        }
    }

    var downloadSize: Int64 {
        switch self {
        case .bokbok(let model): model.downloadSize
        case .chatterbox(let model): model.downloadSize
        }
    }

    /// Chatterbox Nano has one speed, and can speak with voices that were made here.
    var isChatterbox: Bool { if case .chatterbox = self { true } else { false } }

    func isDownloaded() -> Bool {
        switch self {
        case .bokbok(let model): model.isDownloaded()
        case .chatterbox(let model): model.isDownloaded()
        }
    }

    /// Returns at once if the files are there. What it returns opens them.
    func download(
        progress: @escaping @Sendable (DownloadProgress) -> Void
    ) async throws -> @Sendable (Accelerator) async throws -> any SpeechEngine {
        switch self {
        case .bokbok(let model):
            let files = try await model.download(progress: progress)
            return { try await BokbokTTS(files, accelerator: $0, cpuFallback: true, interruptions: .pause) }
        case .chatterbox(let model):
            let files = try await model.download(progress: progress)
            return { try await ChatterboxTTS(files, accelerator: $0, cpuFallback: true, interruptions: .pause) }
        }
    }

    func deleteDownload() async throws {
        switch self {
        case .bokbok(let model): try await model.deleteDownload()
        case .chatterbox(let model): try await model.deleteDownload()
        }
    }
}

/// What the screen needs of both engines.
protocol SpeechEngine: Sendable {
    var voices: [String] { get }
    var state: SpeechState { get }
    var states: AsyncStream<SpeechState> { get }
    var accelerator: Accelerator { get }
    var acceleratorProblem: String? { get }
    func use(_ accelerator: Accelerator) async throws
    /// An engine with one speed ignores the other ones.
    func say(
        _ text: String, voice: String, speed: Float, onWord: @escaping @Sendable (SpokenWord) -> Void
    ) async throws -> SpeechResult
    func pieces(of text: String) -> SpeechStream
    func pause()
    func resume() async -> Bool
    func stop()
    func close()
}

extension BokbokTTS: SpeechEngine {
    func say(
        _ text: String, voice: String, speed: Float, onWord: @escaping @Sendable (SpokenWord) -> Void
    ) async throws -> SpeechResult {
        try await speak(text, voice: voice, speed: speed, onWord: onWord)
    }

    func pieces(of text: String) -> SpeechStream { stream(text) }
}

extension ChatterboxTTS: SpeechEngine {
    func say(
        _ text: String, voice: String, speed: Float, onWord: @escaping @Sendable (SpokenWord) -> Void
    ) async throws -> SpeechResult {
        try await speak(text, voice: voice, onWord: onWord)
    }

    func pieces(of text: String) -> SpeechStream { stream(text) }
}
