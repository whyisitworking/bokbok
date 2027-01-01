import Bokbok

public final class LibraryEngines: Engines {
    public init() { fatalError("Task 4") }
    /// Whether this device can run Chatterbox.
    nonisolated public static var hasChatterbox: Bool { ChatterboxTTS.isSupported }
    public func engine(for voice: Voice, options: EngineOptions) async throws -> any SpeechEngine { fatalError("Task 4") }
    public func close() async { fatalError("Task 4") }
    public func forget(_ voice: Voice) async { fatalError("Task 4") }
}
