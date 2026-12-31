import AVFoundation
import os
import SwiftUI

/// Records one channel of the microphone, as it is: without echo cancellation or noise suppression. The recording is
/// only ever in memory.
@MainActor
final class VoiceRecorder: ObservableObject {
    struct Recording {
        var samples: [Float] = []
        var sampleRate: Double
        var seconds: Double { Double(samples.count) / sampleRate }
    }

    enum Problem: Equatable {
        case notAllowed
        case other(String)
    }

    /// A voice needs more than the first. It hears nothing new after the second.
    static let shortest = 5.0
    static let longest = 30.0

    @Published private(set) var isRecording = false
    @Published private(set) var isPlaying = false
    @Published private(set) var seconds = 0.0
    /// 0 to 1.
    @Published private(set) var level = 0.0
    /// Only if it is long enough.
    @Published private(set) var recording: Recording?
    @Published private(set) var problem: Problem?

    private var engine: AVAudioEngine?
    private var tape: Tape?
    private var watching: Task<Void, Never>?
    private var isStarting = false
    /// Counts what ends a start that waits for the permission.
    private var drops = 0

    // MARK: Recording

    /// Asks for the microphone the first time.
    func record() {
        guard !isRecording, !isStarting else { return }
        drop()
        isStarting = true
        Task { [drops] in
            defer { isStarting = false }
            let isAllowed = await Self.askForMicrophone()
            guard drops == self.drops else { return }
            guard isAllowed else { return problem = .notAllowed }
            do { try start() } catch {
                end()
                problem = .other("The microphone cannot be used now: \(error.localizedDescription)")
            }
        }
    }

    private static func askForMicrophone() async -> Bool {
        if #available(iOS 17, *) { return await AVAudioApplication.requestRecordPermission() }
        return await withCheckedContinuation { continuation in
            AVAudioSession.sharedInstance().requestRecordPermission { continuation.resume(returning: $0) }
        }
    }

    private struct NoMicrophone: LocalizedError {
        var errorDescription: String? { "there is none." }
    }

    private func start() throws {
        let session = AVAudioSession.sharedInstance()
        // The mode with the least processing by the system.
        try session.setCategory(.record, mode: .measurement)
        try session.setActive(true)
        let engine = AVAudioEngine()
        self.engine = engine
        let format = engine.inputNode.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw NoMicrophone() }
        let tape = Tape(sampleRate: format.sampleRate, seconds: Self.longest)
        self.tape = tape
        engine.inputNode.installTap(onBus: 0, bufferSize: 4096, format: format) { @Sendable buffer, _ in
            guard let channel = buffer.floatChannelData?[0] else { return }
            tape.add(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
        }
        try engine.start()
        isRecording = true
        watching = Task { [weak self] in
            // Until something ends it.
            while !Task.isCancelled {
                self?.look(at: tape)
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
    }

    private func look(at tape: Tape) {
        let now = tape.now
        seconds = Double(now.count) / tape.sampleRate
        // From -50 dB, a quiet room, to full.
        level = min(max(1 + 20 * log10(Double(max(now.loudness, 1e-6))) / 50, 0), 1)
        if now.isFull { stop() }
    }

    /// Keeps what there is, if it is long enough.
    func stop() {
        guard isRecording, let tape else { return }
        end()
        let new = Recording(samples: tape.take(), sampleRate: tape.sampleRate)
        seconds = new.seconds
        if new.seconds > Self.shortest {
            recording = new
        } else {
            let length = new.seconds.formatted(.number.precision(.fractionLength(1)))
            problem = .other("That was only \(length) seconds. A voice needs more than 5, and 10 to 15 are best.")
        }
    }

    /// Another microphone, or other headphones. Not every change is one of this engine.
    func engineChanged(_ changed: AVAudioEngine?) { if let engine, engine === changed { interrupt() } }

    /// A call, or another app in front. Half a recording is of no use.
    func interrupt() {
        if isPlaying { stopPlaying() }
        guard isRecording else { return }
        drop()
        problem = .other("The recording was interrupted. Record it again.")
    }

    /// Forgets everything.
    func drop() {
        drops += 1
        end()
        (recording, problem, seconds) = (nil, nil, 0)
    }

    /// Gives the microphone, or the sound, back.
    private func end() {
        watching?.cancel()
        watching = nil
        guard let engine else { return }
        if tape != nil { engine.inputNode.removeTap(onBus: 0) }
        engine.stop()
        (self.engine, tape) = (nil, nil)
        (isRecording, isPlaying, level) = (false, false, 0)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    // MARK: Listening

    func play() {
        guard let recording, !isRecording, !isPlaying else { return }
        problem = nil
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback)
            try session.setActive(true)
            let (engine, node) = (AVAudioEngine(), AVAudioPlayerNode())
            let count = AVAudioFrameCount(recording.samples.count)
            guard let format = AVAudioFormat(standardFormatWithSampleRate: recording.sampleRate, channels: 1),
                let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count)
            else { return }
            buffer.frameLength = buffer.frameCapacity
            recording.samples.withUnsafeBufferPointer {
                buffer.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count)
            }
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: format)
            self.engine = engine
            try engine.start()
            node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { @Sendable [weak self] _ in
                Task { @MainActor in if let self, self.engine === engine { self.stopPlaying() } }
            }
            node.play()
            isPlaying = true
        } catch {
            end()
            problem = .other("The sound cannot be played now: \(error.localizedDescription)")
        }
    }

    func stopPlaying() { if isPlaying { end() } }
}

/// What the microphone gives, on a thread of the system.
private final class Tape: Sendable {
    let sampleRate: Double
    private let limit: Int
    private let state = OSAllocatedUnfairLock(initialState: (samples: [Float](), loudness: Float(0)))

    init(sampleRate: Double, seconds: Double) {
        self.sampleRate = sampleRate
        let limit = Int(seconds * sampleRate)
        self.limit = limit
        state.withLock { $0.samples.reserveCapacity(limit) }
    }

    func add(_ new: UnsafeBufferPointer<Float>) {
        guard !new.isEmpty else { return }
        let loudness = (new.reduce(0) { $0 + $1 * $1 } / Float(new.count)).squareRoot()
        state.withLockUnchecked { state in
            state.samples.append(contentsOf: new.prefix(limit - state.samples.count))
            state.loudness = loudness
        }
    }

    var now: (count: Int, loudness: Float, isFull: Bool) {
        state.withLock { ($0.samples.count, $0.loudness, $0.samples.count >= limit) }
    }

    func take() -> [Float] {
        state.withLock { state in
            defer { state.samples = [] }
            return state.samples
        }
    }
}
