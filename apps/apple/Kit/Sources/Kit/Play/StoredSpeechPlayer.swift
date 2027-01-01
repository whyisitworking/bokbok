import Foundation

public final class StoredSpeechPlayer: SpeechPlayer {
    public let state = Live(PlayerState())
    public let sentences = Live<[Range<Int>]>([])
    public var onFault: ((EngineFault) -> Void)?

    /// `folder` is for its sound files: it is emptied at the start.
    public init(engines: any Engines, output: any SoundOutput, rights: any SoundRights, timing: any Timing, folder: URL) {
        fatalError("Task 2")
    }
    public func open(_ text: String, voice: Voice, speed: Double, sentence: Int) { fatalError("Task 2") }
    public func play() { fatalError("Task 2") }
    public func pause(_ cause: Cause?) { fatalError("Task 2") }
    public func jump(to sentence: Int) { fatalError("Task 2") }
    public func jump(by seconds: Int) { fatalError("Task 2") }
    public func jump(toFraction fraction: Double) { fatalError("Task 2") }
    public func set(voice: Voice) { fatalError("Task 2") }
    public func set(speed: Double) { fatalError("Task 2") }
    public func set(options: EngineOptions) { fatalError("Task 2") }
    public func fadeOut() { fatalError("Task 2") }
    public func makeAll(_ onProgress: @escaping (Double, Double) -> Void) async throws -> any MadeSound { fatalError("Task 2") }
    public func unlock() { fatalError("Task 2") }
}
