import Foundation

public final class Saver {
    public let state = Live(SaveState.none)
    public init(
        player: any SpeechPlayer,
        writer: @escaping @Sendable (_ file: URL, _ m4a: Bool) throws -> any AudioWriter = { try audioWriter($0, m4a: $1) }
    ) { fatalError("Task 10") }
    public func start(_ request: SaveRequest, text: String, to place: any SavePlace) { fatalError("Task 10") }
    public func cancel() { fatalError("Task 10") }
    /// Closes the result.
    public func dismiss() { fatalError("Task 10") }
}
