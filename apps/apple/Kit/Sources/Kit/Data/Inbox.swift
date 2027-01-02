import Foundation

nonisolated public enum Incoming: Equatable, Sendable {
    case text(String, playsAtOnce: Bool)
    /// The app's own copy, to be deleted after reading, and the name that the person knows.
    case file(URL, name: String)
}

/// What the Share menu left for the app, in the folder that both can reach. Off the main actor in the extension.
///
/// A text is a file in it, a file is a folder with "name.txt" and "content". The names sort in the order of arrival.
nonisolated public struct Inbox: Sendable {
    private let folder: URL

    public init(_ folder: URL) { self.folder = folder }

    public func put(_ text: String) throws {
        try put { try Data(text.utf8).write(to: $0) }
    }

    /// Copies the file.
    public func put(_ file: URL, name: String) throws {
        try put { new in
            try FileManager.default.createDirectory(at: new, withIntermediateDirectories: false)
            try Data(name.utf8).write(to: new.appending(path: "name.txt"))
            try FileManager.default.copyItem(at: file, to: new.appending(path: "content"))
        }
    }

    /// All of it, the oldest first, and empties it. Texts do not play at once. Files are in the temporary folder then.
    public func take() -> [Incoming] {
        let files = FileManager.default
        let names = ((try? files.contentsOfDirectory(atPath: folder.path)) ?? []).filter { !$0.hasPrefix(".") }.sorted()
        return names.compactMap { entry in
            let url = folder.appending(path: entry)
            defer { try? files.removeItem(at: url) }
            if let data = try? Data(contentsOf: url) { return .text(String(decoding: data, as: UTF8.self), playsAtOnce: false) }
            guard let name = try? Data(contentsOf: url.appending(path: "name.txt")) else { return nil }
            let copy = files.temporaryDirectory.appending(path: UUID().uuidString)
            guard (try? files.moveItem(at: url.appending(path: "content"), to: copy)) != nil else { return nil }
            return .file(copy, name: String(decoding: name, as: UTF8.self))
        }
    }

    /// Written under a hidden name first, then moved, so the app never sees half of it.
    private func put(_ write: (URL) throws -> Void) throws {
        let files = FileManager.default
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        let new = folder.appending(path: ".\(UUID().uuidString)")
        do {
            try write(new)
            // The time in milliseconds, and a counter for what arrives within the same one.
            let time = String(format: "%013lld", Int64(Date().timeIntervalSince1970 * 1000))
            var counter = 0
            while true {
                let url = folder.appending(path: "\(time)-\(String(format: "%04d", counter))")
                do {
                    return try files.moveItem(at: new, to: url)
                } catch CocoaError.fileWriteFileExists {
                    counter += 1
                }
            }
        } catch {
            try? files.removeItem(at: new)
            throw error
        }
    }
}
