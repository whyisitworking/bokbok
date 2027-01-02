import Foundation

/// A folder of the app. Adds " (1)" and so on if the name is taken, for the audio or for the captions.
nonisolated public struct FolderPlace: SavePlace {
    private let folder: URL

    public init(_ folder: URL) { self.folder = folder }

    public func take(_ name: String, audio: URL, captions: URL?) throws -> SavedFiles {
        let files = FileManager.default
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        func place(_ name: String, _ ending: String) -> URL { folder.appending(path: "\(name).\(ending)") }
        var free = name
        var number = 0
        while [audio.pathExtension, "srt"].contains(where: { files.fileExists(atPath: place(free, $0).path) }) {
            number += 1
            free = "\(name) (\(number))"
        }
        let sound = place(free, audio.pathExtension)
        let text = captions.map { _ in place(free, "srt") }
        if let captions, let text { try files.moveItem(at: captions, to: text) }
        do {
            try files.moveItem(at: audio, to: sound)
        } catch {
            if let text { try? files.removeItem(at: text) }
            throw error
        }
        return SavedFiles(name: free, audio: sound, captions: text)
    }
}

/// The file that the person chose in the Mac's save panel. Replaces what is there; they have agreed to that.
nonisolated public struct ChosenPlace: SavePlace {
    private let chosen: URL

    public init(_ audio: URL) { chosen = audio }

    public func take(_ name: String, audio: URL, captions: URL?) throws -> SavedFiles {
        let files = FileManager.default
        let isNew = !files.fileExists(atPath: chosen.path)
        if isNew {
            try files.moveItem(at: audio, to: chosen)
        } else {
            // The new file has to be on the volume of the old one before they can change places.
            let folder = try files.url(for: .itemReplacementDirectory, in: .userDomainMask, appropriateFor: chosen, create: true)
            defer { try? files.removeItem(at: folder) }
            let staged = folder.appending(path: chosen.lastPathComponent)
            try files.moveItem(at: audio, to: staged)
            _ = try files.replaceItemAt(chosen, withItemAt: staged)
        }
        let bare = chosen.deletingPathExtension()
        var text: URL?
        if let captions {
            let beside = bare.appendingPathExtension("srt")
            do {
                try write(Data(contentsOf: captions), to: beside)
            } catch {
                if isNew { try? files.removeItem(at: chosen) }
                throw error
            }
            text = beside
        }
        return SavedFiles(name: bare.lastPathComponent, audio: chosen, captions: text)
    }

    /// In place: the sandbox allows this one file, and no temporary one beside it.
    private func write(_ data: Data, to captions: URL) throws {
        #if os(macOS)
        let related = RelatedFile(captions, of: chosen)
        NSFileCoordinator.addFilePresenter(related)
        defer { NSFileCoordinator.removeFilePresenter(related) }
        var refused: NSError?
        var failed: (any Error)?
        NSFileCoordinator(filePresenter: related).coordinate(writingItemAt: captions, options: .forReplacing, error: &refused) {
            do { try data.write(to: $0) } catch { failed = error }
        }
        if let error = failed ?? refused { throw error }
        #else
        try data.write(to: captions)
        #endif
    }
}

#if os(macOS)
/// Tells the sandbox that the captions belong to the audio that the person chose.
nonisolated private final class RelatedFile: NSObject, NSFilePresenter {
    let presentedItemURL: URL?
    let primaryPresentedItemURL: URL?
    let presentedItemOperationQueue = OperationQueue()

    init(_ file: URL, of primary: URL) { (presentedItemURL, primaryPresentedItemURL) = (file, primary) }
}
#endif
