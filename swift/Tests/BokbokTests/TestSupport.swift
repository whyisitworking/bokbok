import AVFoundation
import CBokbok
import Foundation
import os
import Testing
@testable import Bokbok

/// One test at a time in all suites, because some of them measure time.
@Suite(.serialized) enum AllTests {}

/// For answers that must not wait for anything: generous, because a Mac can be busy. What they could wait for takes
/// 1.5 s or longer.
let atOnce = Duration.milliseconds(500)

/// At least 4 pieces.
let longText = String(repeating: "One more sentence about the kitten and the moon. ", count: 40)
let sentence = "Hello there, this is the kitten."

/// The second piece of `slowText` takes this engine 2 s on an M5. The first is short.
func openSlow(
    interruptions: InterruptionBehavior = .stop,
    makeOutput: @escaping @Sendable () -> any AudioOutput = { Player(managesAudioSession: true) }
) async throws -> BokbokTTS {
    try await BokbokTTS(files(of: .mini), threads: 1, interruptions: interruptions, makeOutput: makeOutput)
}

let slowText = "One \(String(repeating: "W", count: 79)) more."

/// The folder with the model files.
func models() -> URL {
    if let folder = ProcessInfo.processInfo.environment["BB_MODELS"] { return URL(fileURLWithPath: folder) }
    return URL(fileURLWithPath: #filePath).appendingPathComponent("../../../../models").standardizedFileURL
}

func files(of model: BokbokModel) -> BokbokModelFiles {
    BokbokModelFiles(url: models().appendingPathComponent(model.rawValue))
}

func pico() -> BokbokModelFiles { files(of: .pico) }

/// The samples of each piece.
func pieces(_ stream: SpeechStream) async throws -> [[Float]] {
    var pieces: [[Float]] = []
    for try await piece in stream { pieces.append(piece.samples) }
    return pieces
}

/// The pieces of a text from a new engine, without the package.
func speakWithTheCApi(_ text: String) throws -> [[Float]] {
    let tts = try #require(bb_tts_open(pico().url.path, 2), "\(String(cString: bb_last_error()))")
    defer { bb_tts_free(tts) }
    try #require(bb_tts_start(tts, text, nil, 1) == 0)
    var pieces: [[Float]] = []
    var samples: UnsafePointer<Float>?
    var count: Int64 = 0
    while bb_tts_next(tts, &samples, &count) > 0 {
        pieces.append(Array(UnsafeBufferPointer(start: samples, count: Int(count))))
    }
    try #require(String(cString: bb_last_error()).isEmpty)
    return pieces
}

/// A temporary folder that goes away with the test.
final class Folder: Sendable {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("BokbokTests-\(UUID().uuidString)")

    deinit { try? FileManager.default.removeItem(at: url) }

    func write(_ data: Data, _ path: String) throws {
        let file = url.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: file)
    }

    func names(_ path: String) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: url.appendingPathComponent(path).path)) ?? []).sorted()
    }

    func size(_ path: String) -> Int? {
        (try? Data(contentsOf: url.appendingPathComponent(path)))?.count
    }
}

/// A real player that has started, without a speech.
final class Playing: @unchecked Sendable {
    let player: Player
    /// Another one after a pause.
    var engine: AVAudioEngine { player.audioEngine! }
    let interrupted = Flag()
    let start: ContinuousClock.Instant

    init(extraLatency: Double = 0) throws {
        // Almost silent, because of the clicks.
        player = Player(managesAudioSession: true, volume: 0.001, extraLatency: extraLatency)
        let (player, interrupted) = (player, interrupted)
        try player.start { _ in
            interrupted.set()
            player.stop()
        }
        start = .now
    }

    deinit { player.stop() }

    var time: Duration { ContinuousClock.now - start }

    func enqueue(_ seconds: Double, click: Bool = false) async {
        var samples = [Float](repeating: 0, count: Int(seconds * 24_000))
        if click { samples[0] = 1 }
        await player.enqueue(samples)
    }

    /// The times at which the clicks from now on reach the ear, in seconds of the host's clock.
    func clicks() -> Clicks {
        let node = node
        let clicks = Clicks()
        let latency = node.outputPresentationLatency
        node.installTap(onBus: 0, bufferSize: 1024, format: nil) { @Sendable buffer, time in
            let samples = UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength))
            let start = AVAudioTime.seconds(forHostTime: time.hostTime) + latency
            for (index, sample) in samples.enumerated() where sample > 0.5 {
                clicks.add(start + Double(index) / 24_000)
            }
        }
        return clicks
    }

    private var node: AVAudioPlayerNode {
        engine.attachedNodes.compactMap { $0 as? AVAudioPlayerNode }.first!
    }

    func sleep(until seconds: Double) async throws {
        try await Task.sleep(until: start + .seconds(seconds))
    }

    func notifyOfChange() {
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: engine)
    }

    /// Holds up the thread on which the node reports, once all that is scheduled now has been heard.
    func delayNews(by seconds: Double) {
        _ = player.audioEngine // waits for the player's queue, so that this comes after the pieces before it
        let node = node
        let buffer = AVAudioPCMBuffer(pcmFormat: node.outputFormat(forBus: 0), frameCapacity: 240)!
        buffer.frameLength = 240
        node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { _ in
            Thread.sleep(forTimeInterval: seconds)
        }
    }
}

final class Clicks: Sendable {
    private let times = OSAllocatedUnfairLock(initialState: [Double]())
    var all: [Double] { times.withLock { $0 } }
    func add(_ time: Double) { times.withLock { $0.append(time) } }
}

/// The words that an app has been told, and when.
final class WordLog: Sendable {
    private let state = OSAllocatedUnfairLock(initialState: [(word: SpokenWord, time: ContinuousClock.Instant)]())
    var all: [SpokenWord] { state.withLock { $0.map(\.word) } }
    var times: [ContinuousClock.Instant] { state.withLock { $0.map(\.time) } }
    @Sendable func add(_ word: SpokenWord) { state.withLock { $0.append((word, .now)) } }
}

final class Flag: Sendable {
    private let value = OSAllocatedUnfairLock(initialState: false)
    var isSet: Bool { value.withLock { $0 } }
    /// Returns whether this was the first time.
    @discardableResult func set() -> Bool {
        value.withLock { value in
            defer { value = true }
            return !value
        }
    }
}

/// The outputs that an engine has made, one per speech.
final class Fakes: Sendable {
    private let made = OSAllocatedUnfairLock(initialState: [FakeOutput]())
    private let make: @Sendable () -> FakeOutput
    private let engine = OSAllocatedUnfairLock<BokbokTTS?>(initialState: nil)
    /// If the test has put it here.
    var tts: BokbokTTS? {
        get { engine.withLock { $0 } }
        set { engine.withLock { $0 = newValue } }
    }

    init(_ make: @escaping @Sendable () -> FakeOutput) { self.make = make }

    var all: [FakeOutput] { made.withLock { $0 } }

    func open() async throws -> BokbokTTS {
        try await BokbokTTS(pico()) { [self] in next() }
    }

    func next() -> FakeOutput {
        let output = make()
        made.withLock { $0.append(output) }
        return output
    }

    func first() async throws -> FakeOutput { try await number(0) }
    func second() async throws -> FakeOutput { try await number(1) }

    private func number(_ index: Int) async throws -> FakeOutput {
        try await wait { all.count > index }
        return all[index]
    }
}

extension Trait where Self == ConditionTrait {
    /// For tests with the real player. A machine without any sound output, as in a data centre, sets `BB_NO_SOUND=1`.
    static var needsSound: Self {
        .disabled(if: ProcessInfo.processInfo.environment["BB_NO_SOUND"] == "1", "It needs a sound output.")
    }
}

struct WaitedTooLong: Error {}

/// Waits for a condition, but not forever.
func wait(
    isolation: isolated (any Actor)? = #isolation, until condition: () async throws -> Bool
) async throws {
    let deadline = ContinuousClock.now + .seconds(30)
    while try await !condition() {
        if ContinuousClock.now > deadline { throw WaitedTooLong() }
        try await Task.sleep(for: .milliseconds(1))
    }
}

/// Plays everything at once, or keeps it.
final class FakeOutput: AudioOutput, @unchecked Sendable {
    struct State {
        var started = false
        var stopped = false
        var paused = false
        var pauses = 0
        var finishing = false
        var pieces = 0
        var samples = 0
        var onInterruption: (@Sendable (String?) -> Void)?
        var waiting: [CheckedContinuation<Void, Never>] = []
        /// Instead of what it has got.
        var clock: Int??
        var looks = 0
        /// Since the first look, if the clock runs.
        var ranSince: ContinuousClock.Instant?
        var waitingForClock: CheckedContinuation<Int?, Never>?
    }

    private let state = OSAllocatedUnfairLock(initialState: State())
    private let consumes: Bool
    private let holdsFinish: Bool
    private let startError: (any Error)?
    /// When it takes 2 s to tell the time, unless it is stopped meanwhile.
    enum SlowClock { case never, always, onceStopped }
    private let slowClock: SlowClock
    private let runsFrom: Int?
    /// Whether the system allows it to go on, and how long that takes.
    private let resuming = OSAllocatedUnfairLock(initialState: (allowed: true, delay: 0.0))
    var allowsResume: Bool {
        get { resuming.withLock { $0.allowed } }
        set { resuming.withLock { $0.allowed = newValue } }
    }
    var resumeDelay: Double {
        get { resuming.withLock { $0.delay } }
        set { resuming.withLock { $0.delay = newValue } }
    }
    private let queue = DispatchQueue(label: "FakeOutput")
    weak var fakes: Fakes?

    init(
        consumes: Bool = true, holdsFinish: Bool = false, startError: (any Error)? = nil,
        slowClock: SlowClock = .never, runsFrom: Int? = nil
    ) {
        self.slowClock = slowClock
        self.runsFrom = runsFrom
        self.consumes = consumes
        self.holdsFinish = holdsFinish
        self.startError = startError
    }

    var started: Bool { state.withLock { $0.started } }
    var stopped: Bool { state.withLock { $0.stopped } }
    var paused: Bool { state.withLock { $0.paused } }
    var pauses: Int { state.withLock { $0.pauses } }
    var pieces: Int { state.withLock { $0.pieces } }
    var samples: Int { state.withLock { $0.samples } }
    /// How often somebody has asked for its clock.
    var looks: Int { state.withLock { $0.looks } }
    /// What it says that has been heard.
    var clock: Int? {
        get { state.withLock { $0.clock ?? $0.samples } }
        set { state.withLock { $0.clock = .some(newValue) } }
    }

    var ranSince: ContinuousClock.Instant? { state.withLock { $0.ranSince } }

    func heard() async -> Int? {
        if slowClock == .always || slowClock == .onceStopped && stopped { return await heardLate() }
        return state.withLock { state in
            state.looks += 1
            if state.paused { return nil }
            if let runsFrom {
                let since = state.ranSince ?? .now
                state.ranSince = since
                return runsFrom + Int((ContinuousClock.now - since) / .samples(1))
            }
            return state.clock ?? state.samples
        }
    }

    private func heardLate() async -> Int? {
        await withCheckedContinuation { continuation in
            state.withLock { state in
                state.looks += 1
                state.waitingForClock = continuation
            }
            DispatchQueue.global().asyncAfter(deadline: .now() + 2) { [state] in
                let (waiting, clock) = state.withLock { ($0.waitingForClock.take(), $0.clock ?? $0.samples) }
                waiting?.resume(returning: clock)
            }
        }
    }

    func start(onInterruption: @escaping @Sendable (String?) -> Void) throws {
        if let startError { throw startError }
        state.withLock {
            precondition(!$0.started)
            $0.started = true
            $0.onInterruption = onInterruption
        }
    }

    func enqueue(_ samples: [Float]) async {
        await hold { state in
            state.pieces += 1
            state.samples += samples.count
            return !self.consumes && state.pieces >= 2
        }
    }

    func finish() async {
        await hold { state in
            state.finishing = true
            return self.holdsFinish || state.paused
        }
    }

    func pause() {
        queue.async { [state] in state.withLock { ($0.paused, $0.pauses) = (true, $0.pauses + 1) } }
    }

    func resume(_ done: @escaping @Sendable (Bool) -> Void) {
        queue.async { [self] in
            Thread.sleep(forTimeInterval: resumeDelay)
            let succeeds = allowsResume
            let goesOn = state.withLock { state in
                if succeeds { state.paused = false }
                return !state.stopped && succeeds
            }
            done(goesOn)
            if goesOn, !holdsFinish, consumes { releaseAll() }
        }
    }

    func stop() {
        let waiting = state.withLock { state in
            state.stopped = true
            return state.waitingForClock.take()
        }
        waiting?.resume(returning: nil)
        releaseAll()
    }

    /// With `failure`, it cannot be repaired.
    func interrupt(failure: String? = nil) { state.withLock { $0.onInterruption }?(failure) }

    func releaseAll() {
        let waiting = state.withLock { state in
            defer { state.waiting = [] }
            return state.waiting
        }
        waiting.forEach { $0.resume() }
    }

    func until(_ condition: @Sendable (State) -> Bool) async throws {
        try await wait { state.withLock { condition($0) } }
    }

    private func hold(_ needed: @Sendable (inout State) -> Bool) async {
        await withCheckedContinuation { continuation in
            let waits = state.withLock { state in
                guard needed(&state), !state.stopped else { return false }
                state.waiting.append(continuation)
                return true
            }
            if !waits { continuation.resume() }
        }
    }
}
