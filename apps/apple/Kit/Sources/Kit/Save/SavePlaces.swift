import Foundation

/// A folder of the app. Adds " (1)" and so on if the name is taken, for the audio or for the captions.
nonisolated public struct FolderPlace: SavePlace {
    public init(_ folder: URL) { fatalError("Task 10") }
    public func take(_ name: String, audio: URL, captions: URL?) throws -> SavedFiles { fatalError("Task 10") }
}

/// The file that the person chose in the Mac's save panel. Replaces what is there; they have agreed to that.
nonisolated public struct ChosenPlace: SavePlace {
    public init(_ audio: URL) { fatalError("Task 10") }
    public func take(_ name: String, audio: URL, captions: URL?) throws -> SavedFiles { fatalError("Task 10") }
}
