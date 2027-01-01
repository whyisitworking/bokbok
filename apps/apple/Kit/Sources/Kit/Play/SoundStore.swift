import Foundation

/// The sound of one text, in a file. For any thread. The file is gone when this is closed.
nonisolated public final class SoundStore: MadeSound, @unchecked Sendable {
    public init(_ file: URL, sentences: Int) throws { fatalError("Task 1") }
    public var sentences: Int { fatalError("Task 1") }
    /// Ignores parts of a sentence that is complete. Throws the system's error if the device is full, and has then added nothing.
    public func add(_ part: Part) throws { fatalError("Task 1") }
    /// Forgets the sound of sentences that are not complete.
    public func dropIncomplete() { fatalError("Task 1") }
    /// The first sentence from here on that is not complete. ``sentences`` if there is none.
    public func firstMissing(from sentence: Int) -> Int { fatalError("Task 1") }
    public func isComplete(_ sentence: Int) -> Bool { fatalError("Task 1") }
    public func size(_ sentence: Int) -> Int { fatalError("Task 1") }
    public func read(_ sentence: Int, from: Int, count: Int) throws -> [Int16] { fatalError("Task 1") }
    public func words(_ sentence: Int) -> [Word] { fatalError("Task 1") }
    public func close() { fatalError("Task 1") }
}
