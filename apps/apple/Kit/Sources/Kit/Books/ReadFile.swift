import Foundation

nonisolated public struct BookChapter: Equatable, Sendable {
    public var title: String
    public var text: String
    public init(title: String, text: String) { (self.title, self.text) = (title, text) }
}

nonisolated public enum ReadFile: Equatable, Sendable {
    case text(String)
    case book(title: String, chapters: [BookChapter])
    /// Only pictures of pages.
    case noText
    /// Protected by its shop, or with a password.
    case locked
    case unreadable
}

public protocol FileReader: AnyObject {
    /// `name` is the file's own name, such as "Alice.epub".
    func read(_ file: URL, name: String) async -> ReadFile
}
