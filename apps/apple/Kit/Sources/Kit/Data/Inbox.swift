import Foundation

nonisolated public enum Incoming: Equatable, Sendable {
    case text(String, playsAtOnce: Bool)
    /// The app's own copy, to be deleted after reading, and the name that the person knows.
    case file(URL, name: String)
}

/// What the Share menu left for the app, in the folder that both can reach. Off the main actor in the extension.
nonisolated public struct Inbox: Sendable {
    public init(_ folder: URL) { fatalError("Task 4") }
    public func put(_ text: String) throws { fatalError("Task 4") }
    /// Copies the file.
    public func put(_ file: URL, name: String) throws { fatalError("Task 4") }
    /// All of it, the oldest first, and empties it. Texts do not play at once. Files are in the temporary folder then.
    public func take() -> [Incoming] { fatalError("Task 4") }
}
