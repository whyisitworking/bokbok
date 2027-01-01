import Foundation

public typealias ItemID = UUID

/// A text or a book, as Recent shows it.
nonisolated public struct Item: Identifiable, Equatable, Codable, Sendable {
    public var id: ItemID
    public var isBook: Bool
    /// The title of a book, or the first 80 characters of a text, in one line.
    public var title: String
    public var usedAt: Date
    /// How long it is, estimated. For a book, the open chapter.
    public var seconds = 0
    public var chapter = 0
    public var sentence = 0
    /// A ``Voice/key``. Only for books, as `speed`; nil means the one that is chosen now.
    public var voice: String?
    public var speed: Double?
    /// Whether the player has said how fast it was.
    public var toldSpeed = false
    public var isRemoved = false
    public init(id: ItemID, isBook: Bool, title: String, usedAt: Date) {
        (self.id, self.isBook, self.title, self.usedAt) = (id, isBook, title, usedAt)
    }
}

nonisolated public struct ChapterInfo: Equatable, Codable, Sendable {
    public var title: String
    public var characters: Int
    public init(title: String, characters: Int) { (self.title, self.characters) = (title, characters) }
}

/// All texts and books. What throws passes on the system's error, usually a full device, and has then changed nothing.
public protocol Library: AnyObject {
    /// Newest first. Without removed ones.
    var recent: Live<[Item]> { get }
    /// Also a removed one.
    func find(_ id: ItemID) -> Item?
    func addText(_ text: String) throws -> ItemID
    func setText(_ id: ItemID, _ text: String) throws
    /// A book that is there already, with the same title and texts, is found again, with its place.
    func addBook(_ title: String, _ chapters: [BookChapter]) throws -> ItemID
    /// For a book. Empty for a text.
    func chapters(_ id: ItemID) -> [ChapterInfo]
    /// A text is chapter 0.
    func text(_ id: ItemID, chapter: Int) throws -> String
    /// Moves it to the top. Do not change `id`, `isBook`, `title` or `isRemoved`.
    func update(_ id: ItemID, _ edit: (inout Item) -> Void) throws
    func remove(_ id: ItemID)
    func restore(_ id: ItemID)
}

/// Mixes and the person's own voices.
public protocol VoiceShelf: AnyObject {
    var voices: Live<[Voice]> { get }
    /// Where the files of own voices are: private, and never in a backup.
    var folder: URL { get }
    func add(_ voice: Voice) throws
    /// Also deletes the file.
    func delete(_ voice: Voice) throws
}

nonisolated public struct Wanted: Equatable, Codable, Sendable {
    public var download: Download
    public var mobileToo: Bool
    public init(_ download: Download, mobileToo: Bool) { (self.download, self.mobileToo) = (download, mobileToo) }
}

nonisolated public struct Choices: Equatable, Codable, Sendable {
    /// A ``Voice/key``.
    public var voice = Voice.standard.key
    public var speed = 1.0
    public var options = EngineOptions()
    public var m4a = true
    public var captions = false
    public var openItem: ItemID?
    /// What is to be downloaded, the first one first. Survives the end of the app.
    public var wanted: [Wanted] = []
    public init() {}
}

public protocol Preferences: AnyObject {
    var choices: Live<Choices> { get }
    func change(_ edit: (inout Choices) -> Void)
}
