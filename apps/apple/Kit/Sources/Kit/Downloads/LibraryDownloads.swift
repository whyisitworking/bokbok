import Foundation

nonisolated public enum Connection: Equatable, Sendable {
    case none
    /// Costs by the megabyte: a phone network, a shared one from a phone, or Low Data Mode.
    case mobile
    case wifi
}

/// The library's downloads, so that tests can do without the network.
public protocol DownloadSource: AnyObject {
    func size(_ download: Download) -> Int64
    func isThere(_ download: Download) -> Bool
    /// What is on the disk of one that is not finished.
    func received(_ download: Download) -> Int64
    /// Free bytes on the device.
    var free: Int64 { get }
    /// Goes on where it stopped. Ends early when its task is cancelled.
    func fetch(_ download: Download, _ onReceived: @escaping (Int64) -> Void) async throws
    func delete(_ download: Download) async
}

public final class LibraryDownloads: Downloads {
    public let states: Live<[Download: DownloadState]>
    /// What is wanted is in ``Choices/wanted``.
    public init(source: any DownloadSource, connection: Live<Connection>, preferences: any Preferences) { fatalError("Task 9") }
    public func size(_ download: Download) -> Int64 { fatalError("Task 9") }
    public var picoSize: Int64 { fatalError("Task 9") }
    public var isOnWifi: Bool { fatalError("Task 9") }
    public func start(_ download: Download, mobileToo: Bool) { fatalError("Task 9") }
    public func cancel(_ download: Download) { fatalError("Task 9") }
    public func delete(_ download: Download) async { fatalError("Task 9") }
    /// When the app comes to the front: an iPhone stops what runs while it sleeps.
    public func resume() { fatalError("Task 9") }
}

public final class BokbokSource: DownloadSource {
    public init() { fatalError("Task 9") }
    public func size(_ download: Download) -> Int64 { fatalError("Task 9") }
    public func isThere(_ download: Download) -> Bool { fatalError("Task 9") }
    public func received(_ download: Download) -> Int64 { fatalError("Task 9") }
    public var free: Int64 { fatalError("Task 9") }
    public func fetch(_ download: Download, _ onReceived: @escaping (Int64) -> Void) async throws { fatalError("Task 9") }
    public func delete(_ download: Download) async { fatalError("Task 9") }
}

/// Follows the network for as long as the app runs.
public func followConnection() -> Live<Connection> { fatalError("Task 9") }
