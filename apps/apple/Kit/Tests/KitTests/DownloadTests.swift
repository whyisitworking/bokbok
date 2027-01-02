import Foundation
import Testing
@testable import Kit

/// The test ends a download with ``finish(_:)`` or ``fail(_:)``.
private final class FakeSource: DownloadSource {
    var there: Set<Download> = []
    var parts: [Download: Int64] = [:]
    var free: Int64 = 1_000
    var fetched: [Download] = []
    private var running: (Download, CheckedContinuation<Void, any Error>, (Int64) -> Void)?

    func size(_ download: Download) -> Int64 { 364 }
    func isThere(_ download: Download) -> Bool { there.contains(download) }
    func received(_ download: Download) -> Int64 { parts[download] ?? 0 }
    func fetch(_ download: Download, _ onReceived: @escaping (Int64) -> Void) async throws {
        fetched.append(download)
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { running = (download, $0, onReceived) }
        } onCancel: {
            Task { @MainActor in self.end(CancellationError()) }
        }
    }
    func delete(_ download: Download) async {
        there.remove(download)
        parts[download] = nil
    }
    func receive(_ bytes: Int64) {
        parts[running!.0] = bytes
        running!.2(bytes)
    }
    func finish() {
        there.insert(running!.0)
        end(nil)
    }
    func end(_ error: (any Error)?) {
        let (_, continuation, _) = running ?? (.nano, nil, { _ in })
        running = nil
        if let error { continuation?.resume(throwing: error) } else { continuation?.resume() }
    }
}

private final class Setup {
    let source = FakeSource(), connection = Live(Connection.wifi), preferences = FakePreferences(), timing = FakeTiming()
    lazy var downloads = LibraryDownloads(source: source, connection: connection, preferences: preferences)
    subscript(_ download: Download) -> DownloadState { downloads.states.value[download]! }
}

struct DownloadTests {
    @Test func `one after the other, until they are there`() async {
        let s = Setup()
        #expect(s[.kokoro] == .absent && Set(s.downloads.states.value.keys) == Set(Download.allCases))
        s.downloads.start(.kokoro, mobileToo: false)
        s.downloads.start(.nano, mobileToo: false)
        await s.timing.settle()
        #expect(s[.kokoro] == .running(received: 0, total: 364) && s[.nano] == .waiting)
        s.source.receive(142)
        #expect(s[.kokoro] == .running(received: 142, total: 364))
        s.source.finish()
        await s.timing.settle()
        #expect(s[.kokoro] == .ready && s[.nano] == .running(received: 0, total: 364))
        #expect(s.preferences.choices.value.wanted == [Wanted(.nano, mobileToo: false)])
    }
    @Test func `waits for Wi-Fi, unless mobile data is fine`() async {
        let s = Setup()
        s.connection.set(.mobile)
        s.downloads.start(.kokoro, mobileToo: false)
        await s.timing.settle()
        #expect(s[.kokoro] == .waitingForWifi && s.source.fetched.isEmpty)
        s.downloads.start(.nano, mobileToo: true)
        await s.timing.settle()
        #expect(s[.nano] == .running(received: 0, total: 364))  // does not stand behind one that cannot go
        s.source.finish()
        s.connection.set(.wifi)
        await s.timing.settle()
        #expect(s[.kokoro] == .running(received: 0, total: 364))
        s.source.receive(142)
        s.connection.set(.mobile)  // leaves the house
        await s.timing.settle()
        #expect(s[.kokoro] == .waitingForWifi)
    }
    @Test func `stops without a connection, and goes on by itself`() async {
        let s = Setup()
        s.downloads.start(.kokoro, mobileToo: false)
        await s.timing.settle()
        s.source.receive(142)
        s.connection.set(.none)
        await s.timing.settle()
        #expect(s[.kokoro] == .stopped(received: 142, total: 364))
        s.connection.set(.wifi)
        await s.timing.settle()
        #expect(s[.kokoro] == .running(received: 142, total: 364))
        s.source.end(URLError(.badServerResponse))
        await s.timing.settle()
        #expect(s[.kokoro] == .stopped(received: 142, total: 364))  // does not try for ever
        s.downloads.start(.kokoro, mobileToo: false)
        await s.timing.settle()
        #expect(s[.kokoro] == .running(received: 142, total: 364))
    }
    @Test func `goes on after a restart, and not after a cancel`() async {
        let s = Setup()
        s.preferences.change { $0.wanted = [Wanted(.kokoro, mobileToo: false)] }
        s.source.parts[.kokoro] = 142
        await s.timing.settle()
        _ = s.downloads
        await s.timing.settle()
        #expect(s[.kokoro] == .running(received: 142, total: 364))
        s.downloads.cancel(.kokoro)
        await s.timing.settle()
        #expect(s[.kokoro] == .absent && s.preferences.choices.value.wanted.isEmpty)
    }
    @Test func `says how much space it needs, counting what is there`() async {
        let s = Setup()
        s.source.free = 210
        s.downloads.start(.kokoro, mobileToo: false)
        await s.timing.settle()
        #expect(s[.kokoro] == .noSpace(needed: 364, free: 210) && s.source.fetched.isEmpty)
        #expect(s.preferences.choices.value.wanted.isEmpty)
        s.source.parts[.kokoro] = 300
        s.downloads.start(.kokoro, mobileToo: false)
        await s.timing.settle()
        #expect(s[.kokoro] == .running(received: 300, total: 364))
    }
    @Test func `deleted is absent`() async {
        let s = Setup()
        s.source.there = [.kokoro]
        #expect(s[.kokoro] == .ready)
        await s.downloads.delete(.kokoro)
        #expect(s[.kokoro] == .absent)
    }
    @Test func `says again that there is no space`() {
        let s = Setup()
        s.source.free = 210
        var told = 0
        s.downloads.states.watch { if case .noSpace = $0[.kokoro] { told += 1 } }
        s.downloads.start(.kokoro, mobileToo: false)
        s.downloads.start(.kokoro, mobileToo: false)
        #expect(told == 2)
    }
}
