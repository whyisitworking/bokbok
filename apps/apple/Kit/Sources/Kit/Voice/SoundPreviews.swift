import Foundation

public final class SoundPreviews: Previews {
    public let playing = Live<String?>(nil)
    /// Pauses `player` before it makes a sound.
    public init(engines: any Engines, player: any SpeechPlayer) { fatalError("Task 3") }
    public func hear(_ voice: Voice, options: EngineOptions) { fatalError("Task 3") }
    public func hear(_ voice: Voice, saying text: String, options: EngineOptions) { fatalError("Task 3") }
    public func hear(key: String, samples: [Float], sampleRate: Int) { fatalError("Task 3") }
    public func hear(key: String, file: URL) { fatalError("Task 3") }
    public func stop() { fatalError("Task 3") }
}

nonisolated extension Bundle {
    /// The sample of a voice that comes with a model. Nil for mixes and own voices.
    public static func kitSample(_ voice: Voice) -> URL? {
        module.url(forResource: voice.name, withExtension: "m4a", subdirectory: "samples/\(voice.model.rawValue)")
    }
}
