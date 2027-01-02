import Bokbok
import Foundation
#if os(iOS)
import UIKit
#endif

private let shortestRecording = 8

nonisolated public enum OwnProblem: Equatable, Sendable { case tooShort(seconds: Int), noSound, noVoice }

nonisolated public enum OwnStep: Equatable, Sendable {
    case start
    case read(OwnProblem?)
    case recording(seconds: Double)
    case listen(seconds: Double)
    /// `held` is the download that keeps it from going on. Nil while one is running.
    case downloading(received: Int64, total: Int64, held: Download?)
    case making(name: String)
    case ready(Voice)
}

/// From the recording to the voice. The recording is in memory only, and only until there is a voice.
public final class OwnVoiceMaker {
    public let step = Live(OwnStep.start)
    public internal(set) var recording: [Float]?

    private let microphone: any Microphone
    private let downloads: any Downloads
    private let shelf: any VoiceShelf
    private let make: (_ samples: [Float], _ name: String, _ file: URL) async throws -> Void
    private let now: () -> Date
    /// The recording or the making that runs now.
    private var task: Task<Void, Never>?
    /// The voice that waits for its downloads.
    private var pending: (samples: [Float], voice: Voice)?
    /// What was missing at the start: the progress counts all of it, also what arrived during the recording.
    private var wanted: [Download] = []

    /// `make` closes the engines and computes the voice into a file; see ``makeOwnVoice(engines:)``.
    public init(
        microphone: any Microphone, downloads: any Downloads, shelf: any VoiceShelf,
        make: @escaping (_ samples: [Float], _ name: String, _ file: URL) async throws -> Void,
        now: @escaping () -> Date = Date.init
    ) {
        (self.microphone, self.downloads, self.shelf, self.make, self.now) = (microphone, downloads, shelf, make, now)
        downloads.states.watch { [weak self] _ in self?.proceed() }
    }

    /// Nano or Turbo, as the person came from its list. The other one speaks if only that is there.
    public var preferred = Model.chatterbox
    /// Fixed from the start of a recording on.
    private var model: Model?

    private var bestModel: Model {
        let other = preferred == .turbo ? Model.chatterbox : .turbo
        return !isThere(preferred.download!) && isThere(other.download!) ? other : preferred
    }

    private func isThere(_ download: Download) -> Bool { downloads.states.value[download] == .ready }

    /// Of Chatterbox and the voice maker.
    public var missing: [Download] { [(model ?? bestModel).download!, .voiceMaker].filter { !isThere($0) } }

    /// To the page with the text. The downloads are started by ``PageModel/get(_:voice:)``.
    public func start() {
        leave()
        model = bestModel
        wanted = missing
        step.set(.read(nil))
    }

    public func record() {
        switch step.value {
        case .read, .listen: break
        default: return
        }
        recording = nil
        step.set(.recording(seconds: 0))
        task = Task {
            // Left before it began.
            if Task.isCancelled { return }
            let samples = await microphone.record { [step] seconds in
                if case .recording = step.value { step.set(.recording(seconds: seconds)) }
            }
            if Task.isCancelled { return }
            guard let samples else { return step.set(.read(.noSound)) }
            if samples.count < shortestRecording * recordingRate {
                step.set(.read(.tooShort(seconds: samples.count / recordingRate)))
            } else {
                recording = samples
                step.set(.listen(seconds: Double(samples.count) / Double(recordingRate)))
            }
        }
    }

    public func stop() { microphone.stop() }

    /// Waits for the downloads first.
    public func make(_ name: String) {
        guard case .listen = step.value, let recording else { return }
        let id = "own-\(Int64((now().timeIntervalSince1970 * 1000).rounded()))"
        let label = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let voice = Voice(.chatterbox, id, label.isEmpty ? Words.ownDefaultName : label, file: "\(id).cbv")
        wanted += missing.filter { !wanted.contains($0) }
        pending = (recording, voice)
        proceed()
    }

    /// Back to the start. Forgets the recording, and a voice that is being made.
    public func leave() {
        microphone.stop()
        task?.cancel()
        pending = nil
        recording = nil
        model = nil
        step.set(.start)
    }

    /// The page went without its Back: a recording that was made, and its voice, stay for when the page comes again.
    /// All else is left, so that nothing records unseen.
    func pageGone() {
        switch step.value {
        case .listen, .downloading, .making: break
        default: leave()
        }
    }

    /// Makes the waiting voice if all is there, and else shows how far the downloads are.
    private func proceed() {
        guard let (samples, voice) = pending else { return }
        let states = downloads.states.value
        guard wanted.allSatisfy({ states[$0] == .ready }) else {
            var received: Int64 = 0
            var isRunning = false
            for download in wanted {
                switch states[download] {
                case .ready: received += downloads.size(download)
                case .running(let part, _):
                    received += part
                    isRunning = true
                case .stopped(let part, _): received += part
                default: break
                }
            }
            let total = wanted.reduce(0) { $0 + downloads.size($1) }
            let held = isRunning ? nil : wanted.first { states[$0] != .ready }
            return step.set(.downloading(received: received, total: total, held: held))
        }
        pending = nil
        step.set(.making(name: voice.label))
        task = Task { await produce(samples, voice) }
    }

    private func produce(_ samples: [Float], _ voice: Voice) async {
        if Task.isCancelled { return }
        let file = shelf.folder.appending(path: voice.file!)
        do {
            try await make(samples, voice.name, file)
            // The person left. The library cannot be interrupted, so what it has made is deleted.
            if Task.isCancelled { return discard(file) }
            try shelf.add(voice)
            recording = nil
            step.set(.ready(Voice(model ?? bestModel, voice.name, voice.label, file: voice.file)))
        } catch {
            discard(file)
            if Task.isCancelled { return }
            recording = nil
            step.set(.read(.noVoice))
        }
    }

    private func discard(_ file: URL) { try? FileManager.default.removeItem(at: file) }
}

/// Only with Chatterbox and the voice maker downloaded. The engine is closed first, to have its memory.
public func makeOwnVoice(engines: any Engines) -> ([Float], String, URL) async throws -> Void {
    { samples, name, file in
        // Making takes long: the system must not put the app to sleep.
        #if os(macOS)
        let activity = ProcessInfo.processInfo.beginActivity(options: .userInitiated, reason: "Making a voice")
        defer { ProcessInfo.processInfo.endActivity(activity) }
        #else
        UIApplication.shared.isIdleTimerDisabled = true
        defer { UIApplication.shared.isIdleTimerDisabled = false }
        #endif
        await engines.close()
        guard ChatterboxCloning.isDownloaded() else { throw EngineFault.missing }
        // Only returns where the file is: it is there already.
        let cloning = try await ChatterboxCloning.download()
        try await cloning.makeVoice(samples: samples, sampleRate: recordingRate, name: name, to: file)
        var voice = file
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try voice.setResourceValues(values)
    }
}
