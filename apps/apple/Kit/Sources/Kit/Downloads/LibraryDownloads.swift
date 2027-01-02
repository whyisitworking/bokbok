import Bokbok
import Foundation
import Network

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
    public let states: Live<[Download: DownloadState]> = Live([:])
    private let source: any DownloadSource
    private let connection: Live<Connection>
    private let preferences: any Preferences
    private var noSpace: [Download: DownloadState] = [:]
    /// Failed although connected: not tried again by itself.
    private var failed: Set<Download> = []
    private var running: (download: Download, task: Task<Void, Never>)?
    /// Tells the latest run from cancelled ones, whose late results count for nothing.
    private var run = 0
    private var received: Int64 = 0
    /// The app was asleep, so the failure of what runs may only be from that.
    private var tryAgain = false
    private var shown = ContinuousClock.now - .seconds(1)
    private var showLater: Task<Void, Never>?
    /// `.none` at the start may only mean that the network has not answered yet.
    private var isUnanswered: Bool

    /// What is wanted is in ``Choices/wanted``.
    public init(source: any DownloadSource, connection: Live<Connection>, preferences: any Preferences) {
        (self.source, self.connection, self.preferences) = (source, connection, preferences)
        isUnanswered = connection.value == .none
        connection.watch { [weak self] _ in
            self?.isUnanswered = false
            self?.failed = []
            self?.update()
        }
        update()
        if isUnanswered {
            // Without a network the answer is `.none` again, which nobody is told of.
            Task { [weak self] in
                try? await Task.sleep(for: .seconds(1))
                self?.isUnanswered = false
                self?.publish()
            }
        }
    }

    public func size(_ download: Download) -> Int64 { source.size(download) }
    public var picoSize: Int64 { BokbokModel.pico.downloadSize }
    public var isOnWifi: Bool { connection.value == .wifi }

    public func start(_ download: Download, mobileToo: Bool) {
        noSpace[download] = nil
        failed.remove(download)
        // So that the same lack of space is told again.
        publish()
        preferences.change { choices in
            if let at = choices.wanted.firstIndex(where: { $0.download == download }) {
                choices.wanted[at].mobileToo = mobileToo
            } else {
                choices.wanted.append(Wanted(download, mobileToo: mobileToo))
            }
        }
        update()
    }

    public func cancel(_ download: Download) {
        noSpace[download] = nil
        failed.remove(download)
        unwant(download)
        update()
    }

    public func delete(_ download: Download) async {
        cancel(download)
        await source.delete(download)
        publish()
    }

    /// When the app comes to the front: an iPhone stops what runs while it sleeps.
    public func resume() {
        failed = []
        tryAgain = running != nil
        update()
    }

    private var wanted: [Wanted] { preferences.choices.value.wanted }

    private func unwant(_ download: Download) {
        preferences.change { $0.wanted.removeAll { $0.download == download } }
    }

    private func allows(_ wanted: Wanted) -> Bool {
        connection.value == .wifi || (connection.value == .mobile && wanted.mobileToo)
    }

    /// Stops what may not run, starts the next that may, and tells.
    private func update() {
        if let running, !wanted.contains(where: { $0.download == running.download && allows($0) }) {
            running.task.cancel()
            end()
        }
        while running == nil, let next = wanted.first(where: { !failed.contains($0.download) && allows($0) })?.download {
            if source.isThere(next) {
                unwant(next)
            } else if !refuseForSpace(next) {
                begin(next)
            }
        }
        publish()
    }

    private func refuseForSpace(_ download: Download, evenIfItFits: Bool = false) -> Bool {
        let needed = source.size(download) - source.received(download), free = source.free
        guard evenIfItFits || free < needed else { return false }
        noSpace[download] = .noSpace(needed: needed, free: free)
        unwant(download)
        return true
    }

    private func begin(_ download: Download) {
        run += 1
        let number = run
        received = source.received(download)
        shown = .now - .seconds(1)
        tryAgain = false
        let task = Task {
            var failure: (any Error)?
            do {
                try await source.fetch(download) { self.receive($0, number) }
            } catch {
                failure = error
            }
            finish(download, number, failure)
        }
        running = (download, task)
    }

    /// Forgets the run.
    private func end() {
        run += 1
        running = nil
        showLater?.cancel()
        showLater = nil
    }

    private func finish(_ download: Download, _ number: Int, _ failure: (any Error)?) {
        guard number == run else { return }
        end()
        if let failure {
            if isFull(failure) {
                _ = refuseForSpace(download, evenIfItFits: true)
            } else if !tryAgain {
                failed.insert(download)
            }
        } else {
            unwant(download)
        }
        update()
    }

    /// Shows at most ten times a second, and always the last.
    private func receive(_ bytes: Int64, _ number: Int) {
        guard number == run else { return }
        received = bytes
        if showLater != nil { return }
        let wait = shown + .milliseconds(100) - .now
        if wait <= .zero { return show() }
        showLater = Task {
            try? await Task.sleep(for: wait)
            if Task.isCancelled { return }
            showLater = nil
            show()
        }
    }

    private func show() {
        shown = .now
        publish()
    }

    private func publish() {
        states.set(Dictionary(uniqueKeysWithValues: Download.allCases.map { ($0, state($0)) }))
    }

    private func state(_ download: Download) -> DownloadState {
        if source.isThere(download) { return .ready }
        guard let wanted = wanted.first(where: { $0.download == download }) else { return noSpace[download] ?? .absent }
        let total = source.size(download)
        if running?.download == download { return .running(received: received, total: total) }
        if connection.value == .mobile, !wanted.mobileToo { return .waitingForWifi }
        if (connection.value == .none && !isUnanswered) || failed.contains(download) {
            return .stopped(received: source.received(download), total: total)
        }
        return .waiting
    }
}

public final class BokbokSource: DownloadSource {
    /// Asked for often, and each answer looks at the disk.
    private var there: [Download: Bool] = [:]

    public init() {}

    public func size(_ download: Download) -> Int64 {
        switch download {
        case .nano: BokbokModel.nano.downloadSize
        case .mini: BokbokModel.mini.downloadSize
        case .kokoro: BokbokModel.kokoro.downloadSize
        case .chatterbox: ChatterboxModel.nano.downloadSize
        case .turbo: ChatterboxModel.turbo.downloadSize
        case .voiceMaker: ChatterboxCloning.downloadSize
        }
    }

    public func isThere(_ download: Download) -> Bool {
        if let known = there[download] { return known }
        let answer = switch download {
        case .nano: BokbokModel.nano.isDownloaded()
        case .mini: BokbokModel.mini.isDownloaded()
        case .kokoro: BokbokModel.kokoro.isDownloaded()
        case .chatterbox: ChatterboxModel.nano.isDownloaded()
        case .turbo: ChatterboxModel.turbo.isDownloaded()
        case .voiceMaker: ChatterboxCloning.isDownloaded()
        }
        there[download] = answer
        return answer
    }

    // Where version 0.2.0 of the library keeps its files, which it does not tell: <folder>/<revision>/<name>, with
    // ".part" while incomplete.
    public func received(_ download: Download) -> Int64 {
        let (name, source, files): (String, URL?, [String]) = switch download {
        case .nano: ("bokbok", BokbokModel.defaultSource, ["nano.ktw", "nano_en.ktv", "en_frontend.ktf"])
        case .mini: ("bokbok", BokbokModel.defaultSource, ["mini.ktw", "mini_en.ktv", "en_frontend.ktf"])
        case .kokoro: ("bokbok", BokbokModel.defaultSource, ["kokoro.ktw", "kokoro_en.ktv", "en_frontend.ktf"])
        case .chatterbox:
            ("bokbok-chatterbox", ChatterboxModel.defaultSource, ["chatterbox_nano.ktw", "chatterbox_nano.cbv"])
        case .turbo:
            ("bokbok-chatterbox-turbo", nil, ["chatterbox_turbo.ktw", "chatterbox_turbo.cbv"])
        case .voiceMaker: ("bokbok-cloning", ChatterboxCloning.defaultSource, ["chatterbox_nano_clone.ktw"])
        }
        var root = URL.applicationSupportDirectory
        #if os(macOS)
        root.append(path: Bundle.main.bundleIdentifier ?? ProcessInfo.processInfo.processName)
        #endif
        root.append(path: name)
        // The address is ".../<revision>/tts/". The library does not tell Turbo's: its folder holds only one revision.
        let revision = source?.deletingLastPathComponent().lastPathComponent
            ?? (try? FileManager.default.contentsOfDirectory(atPath: root.path(percentEncoded: false)))?
                .first { !$0.hasPrefix(".") }
        guard let revision else { return 0 }
        let folder = root.appending(path: revision)
        func size(_ file: String) -> Int64? {
            let path = folder.appending(path: file).path(percentEncoded: false)
            return (try? FileManager.default.attributesOfItem(atPath: path))?[.size] as? Int64
        }
        return files.reduce(0) { $0 + (size($1) ?? size("\($1).part") ?? 0) }
    }

    public var free: Int64 {
        let values = try? URL.homeDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        // Without an answer the library's own check still holds.
        guard let bytes = values?.volumeAvailableCapacityForImportantUsage else { return .max }
        return max(0, bytes - 50_000_000)
    }

    public func fetch(_ download: Download, _ onReceived: @escaping (Int64) -> Void) async throws {
        defer { there = [:] }
        // The library reports on a thread of its own.
        let (bytes, reports) = AsyncStream.makeStream(of: Int64.self, bufferingPolicy: .bufferingNewest(1))
        let listener = Task { for await received in bytes { onReceived(received) } }
        let progress: @Sendable (DownloadProgress) -> Void = { reports.yield($0.received) }
        var failure: (any Error)?
        do {
            switch download {
            case .nano: _ = try await BokbokModel.nano.download(progress: progress)
            case .mini: _ = try await BokbokModel.mini.download(progress: progress)
            case .kokoro: _ = try await BokbokModel.kokoro.download(progress: progress)
            case .chatterbox: _ = try await ChatterboxModel.nano.download(progress: progress)
            case .turbo: _ = try await ChatterboxModel.turbo.download(progress: progress)
            case .voiceMaker: _ = try await ChatterboxCloning.download(progress: progress)
            }
        } catch {
            failure = error
        }
        reports.finish()
        await listener.value
        guard let failure else { return }
        // The library only says in words that the device is full.
        if free < size(download) - received(download) { throw CocoaError(.fileWriteOutOfSpace) }
        throw failure
    }

    public func delete(_ download: Download) async {
        // A file that cannot be deleted leaves the model there, which the state then shows.
        switch download {
        case .nano: try? await BokbokModel.nano.deleteDownload()
        case .mini: try? await BokbokModel.mini.deleteDownload()
        case .kokoro: try? await BokbokModel.kokoro.deleteDownload()
        case .chatterbox: try? await ChatterboxModel.nano.deleteDownload()
        case .turbo: try? await ChatterboxModel.turbo.deleteDownload()
        case .voiceMaker: try? await ChatterboxCloning.deleteDownload()
        }
        there = [:]
    }
}

/// Follows the network for as long as the app runs.
public func followConnection() -> Live<Connection> {
    // Nothing starts before the first answer.
    let connection = Live(Connection.none)
    let monitor = NWPathMonitor()
    // Holding itself keeps it alive.
    monitor.pathUpdateHandler = { @Sendable [monitor] path in
        _ = monitor
        let new: Connection = path.status != .satisfied ? .none : path.isExpensive || path.isConstrained ? .mobile : .wifi
        MainActor.assumeIsolated { connection.set(new) }
    }
    monitor.start(queue: .main)
    return connection
}
