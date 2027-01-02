import Foundation
#if os(iOS)
import UIKit
#endif

nonisolated private let block = 8192

public final class Saver {
    public let state = Live(SaveState.none)
    private let player: any SpeechPlayer
    private let writer: @Sendable (URL, Bool) throws -> any AudioWriter
    private var task: Task<Void, Never>?

    public init(
        player: any SpeechPlayer,
        writer: @escaping @Sendable (_ file: URL, _ m4a: Bool) throws -> any AudioWriter = { try audioWriter($0, m4a: $1) }
    ) {
        (self.player, self.writer) = (player, writer)
    }

    public func start(_ request: SaveRequest, text: String, to place: any SavePlace) {
        if case .making = state.value { return }
        state.set(.making(made: 0, total: 0))
        task = Task { await save(request, text, place) }
    }

    public func cancel() { task?.cancel() }

    /// Closes the result.
    public func dismiss() {
        if case .making = state.value { return }
        state.set(.none)
    }

    private func save(_ request: SaveRequest, _ text: String, _ place: any SavePlace) async {
        let awake = stayAwake()
        var progress = (made: 0.0, total: 0.0)
        let result: SaveState
        do {
            let sound = try await player.makeAll { made, total in
                progress = (made, total)
                self.state.set(.making(made: made, total: total))
            }
            let (saved, seconds) = try await write(request, text, sound, place, writer)
            result = .done(saved, m4a: request.m4a, seconds: seconds)
        } catch is CancellationError {
            result = .none
        } catch {
            result = isFull(error) ? .full(made: progress.made, total: progress.total) : .failed
        }
        awake()
        // Before the result is told, so that whoever hears it can play again.
        player.unlock()
        state.set(result)
    }

    /// Returns what lets the device sleep again.
    private func stayAwake() -> () -> Void {
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = true
        return { UIApplication.shared.isIdleTimerDisabled = false }
        #else
        let activity = ProcessInfo.processInfo.beginActivity(options: .userInitiated, reason: "Saving audio")
        return { ProcessInfo.processInfo.endActivity(activity) }
        #endif
    }
}

/// Makes both files in a folder of their own, then hands them over. Returns also the length in seconds.
@concurrent nonisolated private func write(
    _ request: SaveRequest, _ text: String, _ sound: any MadeSound, _ place: any SavePlace,
    _ writer: @Sendable (URL, Bool) throws -> any AudioWriter
) async throws -> (SavedFiles, Double) {
    let files = FileManager.default
    let folder = files.temporaryDirectory.appending(path: "save-\(UUID().uuidString)")
    try files.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? files.removeItem(at: folder) }

    let audio = folder.appending(path: request.m4a ? "audio.m4a" : "audio.wav")
    let output = try writer(audio, request.m4a)
    var samples = 0
    for sentence in 0..<sound.sentences {
        var from = 0
        while true {
            try Task.checkCancellation()
            let read = try sound.read(sentence, from: from, count: block)
            if read.isEmpty { break }
            try output.write(read)
            from += read.count
        }
        samples += from
    }
    try output.finish()

    let lines = request.captions ? captions(text, sound) : ""
    var srt: URL?
    if !lines.isEmpty {
        let file = folder.appending(path: "captions.srt")
        try Data(lines.utf8).write(to: file)
        srt = file
    }
    try Task.checkCancellation()
    return (try place.take(cleanFileName(request.name), audio: audio, captions: srt), Double(samples) / Double(sampleRate))
}
