import Foundation

nonisolated public enum Download: String, CaseIterable, Codable, Sendable {
    case nano, mini, kokoro, chatterbox, turbo, voiceMaker

    public var title: String {
        switch self {
        case .nano: "Kitten Nano"
        case .mini: "Kitten Mini"
        case .kokoro: "Kokoro"
        case .chatterbox: "Chatterbox Nano"
        case .turbo: "Chatterbox Turbo"
        case .voiceMaker: "Voice maker"
        }
    }
}

nonisolated extension Model {
    /// Nil for Pico, which is part of the app.
    public var download: Download? {
        switch self {
        case .pico: nil
        case .nano: .nano
        case .mini: .mini
        case .kokoro: .kokoro
        case .chatterbox: .chatterbox
        case .turbo: .turbo
        }
    }
}

/// Sizes in bytes.
nonisolated public enum DownloadState: Equatable, Sendable {
    case absent
    case waitingForWifi
    /// Another download runs first.
    case waiting
    case running(received: Int64, total: Int64)
    /// No connection. Goes on by itself when it is back, or with ``Downloads/start(_:mobileToo:)``.
    case stopped(received: Int64, total: Int64)
    case noSpace(needed: Int64, free: Int64)
    case ready

    /// Somebody asked for it, and it is not there yet.
    public var isActive: Bool {
        switch self {
        case .waitingForWifi, .waiting, .running, .stopped: true
        case .absent, .noSpace, .ready: false
        }
    }
}

public protocol Downloads: AnyObject {
    /// Has all of ``Download``.
    var states: Live<[Download: DownloadState]> { get }
    func size(_ download: Download) -> Int64
    var picoSize: Int64 { get }
    /// Or anything else that costs nothing by the megabyte.
    var isOnWifi: Bool { get }
    /// Only after the person has tapped a button with the size. `mobileToo` only after they agreed to that.
    func start(_ download: Download, mobileToo: Bool)
    /// Keeps what is there for the next time.
    func cancel(_ download: Download)
    /// Close the engines before.
    func delete(_ download: Download) async
}

/// As the app shows sizes: 95 for 95.3 million bytes.
nonisolated public func megabytes(_ bytes: Int64) -> Int { Int((Double(bytes) / 1_000_000).rounded()) }
