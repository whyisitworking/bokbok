import Foundation

nonisolated public struct SaveRequest: Equatable, Sendable {
    public var name: String
    public var m4a: Bool
    public var captions: Bool
    public init(name: String, m4a: Bool, captions: Bool) { (self.name, self.m4a, self.captions) = (name, m4a, captions) }
}

nonisolated public struct SavedFiles: Equatable, Sendable {
    /// Without the extension.
    public var name: String
    public var audio: URL
    /// Nil if they were not asked for, or if nothing is spoken.
    public var captions: URL?
    public init(name: String, audio: URL, captions: URL?) { (self.name, self.audio, self.captions) = (name, audio, captions) }
}

/// Times in seconds.
nonisolated public enum SaveState: Equatable, Sendable {
    case none
    case making(made: Double, total: Double)
    case done(SavedFiles, m4a: Bool, seconds: Double)
    case full(made: Double, total: Double)
    case failed
}

/// Where saved files go. Called off the main actor.
nonisolated public protocol SavePlace: Sendable {
    /// Puts both finished files there, with the same name, or none of them. `name` is clean already; a number may be added.
    /// `audio` ends in "m4a" or "wav", `captions` in "srt"; both are in a temporary folder and may be moved.
    func take(_ name: String, audio: URL, captions: URL?) throws -> SavedFiles
}

/// 24 kHz, one channel, 16 bits. Off the main actor.
nonisolated public protocol AudioWriter: AnyObject {
    func write(_ samples: [Int16]) throws
    /// The file is whole only after this.
    func finish() throws
}

/// The system's error for a full device, wherever it comes from.
nonisolated public func isFull(_ error: any Error) -> Bool {
    let error = error as NSError
    if error.domain == NSCocoaErrorDomain, error.code == NSFileWriteOutOfSpaceError { return true }
    if error.domain == NSPOSIXErrorDomain, [ENOSPC, EDQUOT].contains(Int32(error.code)) { return true }
    return error.underlyingErrors.contains(where: isFull)
}
