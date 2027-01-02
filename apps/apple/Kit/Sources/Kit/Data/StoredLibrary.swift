import CryptoKit
import Foundation

/// One folder per item in `folder`: "item.json", and a text file per chapter. Never in a backup.
public final class StoredLibrary: Library {
    public let recent = Live<[Item]>([])
    private let folder: URL
    private let now: () -> Date
    private var records: [ItemID: Record] = [:]

    /// Deletes what was removed the last time.
    public init(_ folder: URL, now: @escaping () -> Date = Date.init) {
        (self.folder, self.now) = (folder, now)
        makePrivateFolder(folder)
        let files = FileManager.default
        for directory in (try? files.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [] {
            // A new item that never got its name: the app ended while it was written.
            if directory.lastPathComponent.hasPrefix(".") {
                try? files.removeItem(at: directory)
            } else if let data = try? Data(contentsOf: directory.appending(path: "item.json")),
                let record = try? JSONDecoder().decode(Record.self, from: data) {
                if record.item.isRemoved {
                    try? files.removeItem(at: directory)
                } else {
                    records[record.item.id] = record
                }
            }
        }
        publish()
    }

    public func find(_ id: ItemID) -> Item? { records[id]?.item }

    public func addText(_ text: String) throws -> ItemID {
        var item = Item(id: UUID(), isBook: false, title: title(of: text), usedAt: now())
        item.seconds = estimatedSeconds(text.length)
        return try add(Record(item: item), [text])
    }

    public func setText(_ id: ItemID, _ text: String) throws {
        guard var record = records[id] else { return }
        (record.item.title, record.item.usedAt) = (title(of: text), now())
        record.item.seconds = estimatedSeconds(text.length)
        // The new text takes its place only after item.json is written, so a full device changes neither.
        let new = directory(id).appending(path: "0.new")
        defer { try? FileManager.default.removeItem(at: new) }
        try Data(text.utf8).write(to: new)
        try write(record, to: directory(id))
        _ = try FileManager.default.replaceItemAt(file(id, chapter: 0), withItemAt: new)
        records[id] = record
        publish()
    }

    public func addBook(_ title: String, _ chapters: [BookChapter]) throws -> ItemID {
        let hash = hash(title, chapters)
        if var record = records.values.first(where: { $0.hash == hash }) {
            (record.item.usedAt, record.item.isRemoved) = (now(), false)
            try save(record)
            return record.item.id
        }
        var item = Item(id: UUID(), isBook: true, title: title, usedAt: now())
        item.seconds = estimatedSeconds(chapters.first?.text.length ?? 0)
        let infos = chapters.map { ChapterInfo(title: $0.title, characters: $0.text.length) }
        return try add(Record(item: item, chapters: infos, hash: hash), chapters.map(\.text))
    }

    public func chapters(_ id: ItemID) -> [ChapterInfo] { records[id]?.chapters ?? [] }

    public func text(_ id: ItemID, chapter: Int) throws -> String {
        String(decoding: try Data(contentsOf: file(id, chapter: chapter)), as: UTF8.self)
    }

    public func update(_ id: ItemID, _ edit: (inout Item) -> Void) throws {
        guard var record = records[id] else { return }
        let chapter = record.item.chapter
        edit(&record.item)
        record.item.usedAt = now()
        // A book is as long as its open chapter.
        if let chapters = record.chapters, record.item.chapter != chapter, chapters.indices.contains(record.item.chapter) {
            record.item.seconds = estimatedSeconds(chapters[record.item.chapter].characters)
        }
        try save(record)
    }

    public func remove(_ id: ItemID) { mark(id, removed: true) }

    public func restore(_ id: ItemID) { mark(id, removed: false) }

    // Neither can fail for the person: if the device is too full to write it down, it still holds until the app ends.
    private func mark(_ id: ItemID, removed: Bool) {
        guard var record = records[id] else { return }
        record.item.isRemoved = removed
        try? write(record, to: directory(id))
        records[id] = record
        publish()
    }

    private func add(_ record: Record, _ texts: [String]) throws -> ItemID {
        let id = record.item.id
        let new = folder.appending(path: ".\(id.uuidString)")
        do {
            try FileManager.default.createDirectory(at: new, withIntermediateDirectories: true)
            for (chapter, text) in texts.enumerated() {
                try Data(text.utf8).write(to: new.appending(path: "\(chapter).txt"), options: .atomic)
            }
            try write(record, to: new)
            try FileManager.default.moveItem(at: new, to: directory(id))
        } catch {
            try? FileManager.default.removeItem(at: new)
            throw error
        }
        records[id] = record
        publish()
        return id
    }

    private func save(_ record: Record) throws {
        try write(record, to: directory(record.item.id))
        records[record.item.id] = record
        publish()
    }

    private func write(_ record: Record, to directory: URL) throws {
        try JSONEncoder().encode(record).write(to: directory.appending(path: "item.json"), options: .atomic)
    }

    private func publish() {
        recent.set(records.values.map(\.item).filter { !$0.isRemoved }.sorted { $0.usedAt > $1.usedAt })
    }

    private func directory(_ id: ItemID) -> URL { folder.appending(path: id.uuidString) }

    private func file(_ id: ItemID, chapter: Int) -> URL { directory(id).appending(path: "\(chapter).txt") }

    /// The first 80 characters, every run of white space as one space. Stops there, as a text can be very long.
    private func title(of text: String) -> String {
        var title = "", count = 0, space = false
        for character in text {
            if character.isWhitespace {
                space = count > 0
                continue
            }
            if space {
                if count == 79 { break }
                title.append(" ")
                count += 1
                space = false
            }
            title.append(character)
            count += 1
            if count == 80 { break }
        }
        return title
    }

    private func hash(_ title: String, _ chapters: [BookChapter]) -> String {
        var hasher = SHA256()
        for string in [title] + chapters.map(\.text) {
            // The length first, so that where one ends counts too.
            hasher.update(data: Data("\(string.utf8.count):".utf8))
            hasher.update(data: Data(string.utf8))
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

nonisolated private struct Record: Codable {
    var item: Item
    /// Both only for a book.
    var chapters: [ChapterInfo]?
    var hash: String?
}

private func makePrivateFolder(_ folder: URL) {
    try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    var folder = folder, values = URLResourceValues()
    values.isExcludedFromBackup = true
    try? folder.setResourceValues(values)
}

/// "voices.json" and the files of own voices, in one folder. Never in a backup.
public final class StoredShelf: VoiceShelf {
    public let voices = Live<[Voice]>([])
    public let folder: URL
    private var list: URL { folder.appending(path: "voices.json") }

    public init(_ folder: URL) {
        self.folder = folder
        makePrivateFolder(folder)
        if let data = try? Data(contentsOf: list), let stored = try? JSONDecoder().decode([Voice].self, from: data) {
            voices.set(stored)
        }
    }

    public func add(_ voice: Voice) throws { try save(voices.value + [voice]) }

    public func delete(_ voice: Voice) throws {
        try save(voices.value.filter { $0 != voice })
        guard let file = voice.file else { return }
        do {
            try FileManager.default.removeItem(at: folder.appending(path: file))
        } catch CocoaError.fileNoSuchFile {}
    }

    private func save(_ new: [Voice]) throws {
        try JSONEncoder().encode(new).write(to: list, options: .atomic)
        voices.set(new)
    }
}

/// One JSON value in the user defaults. What cannot be read is the default.
public final class StoredPreferences: Preferences {
    public let choices: Live<Choices>
    private let defaults: UserDefaults
    private static let key = "choices"

    public init(_ defaults: UserDefaults) {
        self.defaults = defaults
        let stored = defaults.data(forKey: Self.key).flatMap { try? JSONDecoder().decode(Choices.self, from: $0) }
        choices = Live(stored ?? Choices())
    }

    public func change(_ edit: (inout Choices) -> Void) {
        choices.change(edit)
        if let data = try? JSONEncoder().encode(choices.value) { defaults.set(data, forKey: Self.key) }
    }
}

nonisolated extension Choices {
    private enum Field: String, CodingKey { case voice, speed, options, m4a, captions, openItem, wanted }

    // Field by field, so that one that is missing or new to this version does not lose the others.
    public init(from decoder: any Decoder) throws {
        self.init()
        let stored = try decoder.container(keyedBy: Field.self)
        func read<T: Decodable>(_ field: Field, into value: inout T) {
            if let found = try? stored.decodeIfPresent(T.self, forKey: field) { value = found }
        }
        read(.voice, into: &voice)
        read(.speed, into: &speed)
        read(.options, into: &options)
        read(.m4a, into: &m4a)
        read(.captions, into: &captions)
        openItem = try? stored.decodeIfPresent(ItemID.self, forKey: .openItem)
        read(.wanted, into: &wanted)
    }
}
