import Foundation

/// One folder per item in `folder`: "item.json", and a text file per chapter. Never in a backup.
public final class StoredLibrary: Library {
    public let recent = Live<[Item]>([])
    /// Deletes what was removed the last time.
    public init(_ folder: URL, now: @escaping () -> Date = Date.init) { fatalError("Task 4") }
    public func find(_ id: ItemID) -> Item? { fatalError("Task 4") }
    public func addText(_ text: String) throws -> ItemID { fatalError("Task 4") }
    public func setText(_ id: ItemID, _ text: String) throws { fatalError("Task 4") }
    public func addBook(_ title: String, _ chapters: [BookChapter]) throws -> ItemID { fatalError("Task 4") }
    public func chapters(_ id: ItemID) -> [ChapterInfo] { fatalError("Task 4") }
    public func text(_ id: ItemID, chapter: Int) throws -> String { fatalError("Task 4") }
    public func update(_ id: ItemID, _ edit: (inout Item) -> Void) throws { fatalError("Task 4") }
    public func remove(_ id: ItemID) { fatalError("Task 4") }
    public func restore(_ id: ItemID) { fatalError("Task 4") }
}

/// "voices.json" and the files of own voices, in one folder. Never in a backup.
public final class StoredShelf: VoiceShelf {
    public let voices = Live<[Voice]>([])
    public let folder: URL
    public init(_ folder: URL) { fatalError("Task 4") }
    public func add(_ voice: Voice) throws { fatalError("Task 4") }
    public func delete(_ voice: Voice) throws { fatalError("Task 4") }
}

/// One JSON value in the user defaults. What cannot be read is the default.
public final class StoredPreferences: Preferences {
    public let choices: Live<Choices>
    public init(_ defaults: UserDefaults) { fatalError("Task 4") }
    public func change(_ edit: (inout Choices) -> Void) { fatalError("Task 4") }
}
