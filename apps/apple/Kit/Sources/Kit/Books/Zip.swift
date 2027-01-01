import Foundation

/// Reads a ZIP file: stored and deflated entries, with their checksums.
nonisolated public struct ZipArchive {
    /// Throws if it is not one.
    public init(_ file: URL) throws { fatalError("Task 8") }
    public var names: [String] { fatalError("Task 8") }
    /// Nil if it is not there, damaged, encrypted or larger than `limit` bytes.
    public func data(_ name: String, limit: Int = 50_000_000) -> Data? { fatalError("Task 8") }
}
