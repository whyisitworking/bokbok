import Foundation

public final class AppFileReader: FileReader {
    public init() {}
    /// Goes by what is in the file, and never by its name.
    public func read(_ file: URL, name: String) async -> ReadFile { fatalError("Task 7") }
}

/// UTF-8, UTF-16 with its mark, or Windows-1252. Nil if it is no text.
nonisolated public func decodeText(_ data: Data) -> String? { fatalError("Task 7") }
