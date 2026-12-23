import AVFoundation
import Foundation
import os
import Testing
@testable import KittenOxide

extension AllTests { @Suite struct SpeakTests {
    /// At least 4 pieces.
    let text = String(repeating: "One more sentence about the kitten and the moon. ", count: 40)
    let sentence = "Hello there, this is the kitten."

    // MARK: With a fake output

    @Test func returnsAfterTheLastSample() async throws {
        let fakes = Fakes { FakeOutput(holdsFinish: true) }
        let tts = try await fakes.open()
        let returned = Flag()
        let speech = Task {
            defer { returned.set() }
            return try await tts.speak(sentence)
        }
        let output = try await fakes.first()
        try await output.until { $0.finishing }
        try await Task.sleep(for: .milliseconds(100))
        #expect(!returned.isSet)
        output.releaseAll()
        let result = try await speech.value
        #expect(output.samples > KittenTTS.sampleRate / 2)
        #expect(result.audio == .seconds(Double(output.samples) / 24_000))
        #expect(result.computing > .zero)
        #expect(result.firstAudio >= result.computing)
    }

    @Test func staysTwoPiecesAhead() async throws {
        let fakes = Fakes { FakeOutput(consumes: false) }
        let tts = try await fakes.open()
        let speech = Task { try await tts.speak(text) }
        let output = try await fakes.first()
        try await output.until { $0.pieces == 2 }
        // Every piece goes to the output as soon as it has been computed.
        try await Task.sleep(for: .seconds(1))
        #expect(output.pieces <= 3)
        tts.stop()
        let result = try await speech.value
        #expect(result.audio == .seconds(Double(output.samples) / 24_000))
    }

    /// While a piece is computed, while the output is full, and while the end is heard.
    @Test(arguments: Moment.allCases) func stopReturnsNormally(_ moment: Moment) async throws {
        let (tts, output, speech) = try await speaking(at: moment)
        let start = ContinuousClock.now
        tts.stop()
        #expect(output.stopped)
        _ = try await speech.value
        #expect(ContinuousClock.now - start < .milliseconds(50))
        #expect(try await tts.speak("").audio == .zero)
    }

    @Test func stopBeforeTheFirstPiece() async throws {
        let fakes = Fakes { FakeOutput() }
        let tts = try await fakes.open()
        // Its first piece takes some 200 ms.
        let speech = Task { try await tts.speak(text) }
        try await Task.sleep(for: .milliseconds(30))
        tts.stop()
        #expect(try await speech.value == SpeechResult(audio: .zero, computing: .zero, firstAudio: .zero))
        #expect(!fakes.all.contains { $0.started })
    }

    @Test(arguments: Moment.allCases) func cancelThrowsCancellation(_ moment: Moment) async throws {
        let (_, output, speech) = try await speaking(at: moment)
        let start = ContinuousClock.now
        speech.cancel()
        #expect(output.stopped)
        await #expect(throws: CancellationError.self) { try await speech.value }
        #expect(ContinuousClock.now - start < .milliseconds(50))
    }

    @Test(arguments: Moment.allCases) func interruptionThrowsInterrupted(_ moment: Moment) async throws {
        let (tts, output, speech) = try await speaking(at: moment)
        let start = ContinuousClock.now
        output.interrupt()
        #expect(output.stopped)
        await #expect(throws: KittenError.interrupted) { try await speech.value }
        #expect(ContinuousClock.now - start < .milliseconds(50))
        // Late news from an old output does not touch a new speech.
        let next = Task { try await tts.speak(sentence) }
        _ = try await output.fakes!.second()
        output.interrupt()
        #expect(try await next.value.audio > .zero)
    }

    @Test(arguments: Moment.allCases) func closeThrowsClosed(_ moment: Moment) async throws {
        let (tts, output, speech) = try await speaking(at: moment)
        let start = ContinuousClock.now
        tts.close()
        #expect(output.stopped)
        await #expect(throws: KittenError.closed) { try await speech.value }
        #expect(ContinuousClock.now - start < .milliseconds(50))
        await #expect(throws: KittenError.closed) { try await tts.speak(sentence) }
    }

    @Test(arguments: Moment.allCases) func newSpeakReplacesTheOld(_ moment: Moment) async throws {
        let (tts, output, speech) = try await speaking(at: moment, next: FakeOutput(holdsFinish: true))
        let start = ContinuousClock.now
        let second = Task { try await tts.speak(sentence) }
        await #expect(throws: KittenError.replaced) { try await speech.value }
        #expect(ContinuousClock.now - start < .milliseconds(50))
        #expect(output.stopped)

        // The old one is over, and all that it says from now on is ignored.
        let newer = try await output.fakes!.second()
        output.interrupt()
        speech.cancel()
        try await newer.until { $0.finishing }
        try await Task.sleep(for: .milliseconds(50))
        #expect(!newer.stopped)
        newer.releaseAll()
        #expect(try await second.value.audio == .seconds(Double(newer.samples) / 24_000))
    }

    @Test func newStreamReplacesSpeak() async throws {
        let (tts, output, speech) = try await speaking(at: .finishing)
        for try await _ in tts.stream(sentence) { #expect(output.stopped) }
        await #expect(throws: KittenError.replaced) { try await speech.value }
    }

    @Test func badInputDoesNotEndTheCurrentSpeech() async throws {
        let (tts, output, speech) = try await speaking(at: .finishing)
        await #expect(throws: KittenError.unknownVoice("nobody")) { try await tts.speak(sentence, voice: "nobody") }
        await #expect(throws: KittenError.speedOutOfRange(5)) { try await tts.speak(sentence, speed: 5) }
        #expect(!output.stopped)
        output.releaseAll()
        _ = try await speech.value
    }

    @Test func nothingToSay() async throws {
        let fakes = Fakes { FakeOutput() }
        let tts = try await fakes.open()
        #expect(try await tts.speak("") == SpeechResult(audio: .zero, computing: .zero, firstAudio: .zero))
        #expect(!fakes.all.contains { $0.started })
        for text in [" \n", "...", "🙂"] { try await tts.speak(text) }
    }

    @Test func startFailure() async throws {
        let fakes = Fakes { FakeOutput(startError: CocoaError(.featureUnsupported)) }
        let tts = try await fakes.open()
        await #expect {
            try await tts.speak(sentence)
        } throws: { error in
            guard case .audioOutput? = error as? KittenError else { return false }
            return true
        }
        #expect(try await fakes.first().stopped)
    }

    @Test func stopEndsAStream() async throws {
        let tts = try await KittenTTS(pico())
        // While it computes.
        let (started, signal) = AsyncStream.makeStream(of: Void.self)
        let reading = Task { for try await _ in tts.stream(text) { signal.yield() } }
        for await _ in started { break }
        try await Task.sleep(for: .milliseconds(20))
        let start = ContinuousClock.now
        tts.stop()
        try await reading.value
        #expect(ContinuousClock.now - start < .milliseconds(50))

        // Between two pieces, also if there is a newer speech by the time it asks.
        var stream = tts.stream(text).makeAsyncIterator()
        #expect(try await stream.next() != nil)
        tts.stop()
        for try await _ in tts.stream(sentence) {}
        #expect(try await stream.next() == nil)
    }

    @Test func leavesNothingBehind() async throws {
        weak var output: FakeOutput?
        weak var engine: Engine?
        do {
            let fakes = Fakes { FakeOutput() }
            let tts = try await fakes.open()
            try await tts.speak(sentence)
            output = try await fakes.first()
            engine = tts.engine
        }
        // The last reference may go with a block of the engine's queue.
        try await Task.sleep(for: .milliseconds(100))
        #expect(output == nil)
        #expect(engine == nil)
    }

    // MARK: With the real one, almost silent

    @Test func realPlayer() async throws {
        let player = quietPlayer()
        let tts = try await KittenTTS(pico()) { player }
        let start = ContinuousClock.now
        let speech = Task {
            let result = try await tts.speak(sentence)
            return (result, ContinuousClock.now - start)
        }
        try await Task.sleep(for: .seconds(1))
        let engine = try #require(player.audioEngine)
        let (result, took) = try await speech.value
        // The app may use the audio session from here on, so it must have been released. That comes after the engine.
        #expect(!engine.isRunning)
        #expect(result.audio > .seconds(1))
        #expect(took >= result.audio)
        #expect(took < result.audio + result.firstAudio + .milliseconds(500))
    }

    @Test func outputChanges() async throws {
        let player = quietPlayer()
        let tts = try await KittenTTS(pico()) { player }
        let start = ContinuousClock.now
        let speech = Task { try await tts.speak(sentence) }
        try await Task.sleep(for: .seconds(1))
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: player.audioEngine)
        try await expectWholeSpeech(speech, since: start)
    }

    /// As in a real change: the engine has stopped, and has dropped all that it was given.
    @Test func outputChangesAndStops() async throws {
        let player = quietPlayer()
        let tts = try await KittenTTS(pico()) { player }
        let start = ContinuousClock.now
        let speech = Task { try await tts.speak(sentence) }
        try await Task.sleep(for: .seconds(1))
        let engine = try #require(player.audioEngine)
        engine.stop()
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: engine)
        let result = try await speech.value
        let took = ContinuousClock.now - start
        // Without going on from where it was, it would return early.
        #expect(took >= result.audio)
        #expect(took < result.audio + result.firstAudio + .milliseconds(1500))
    }

    /// As after the system suspended the app: the sound has stopped, and nobody said so.
    @Test func soundStopsWithoutNotice() async throws {
        let player = quietPlayer()
        let tts = try await KittenTTS(pico()) { player }
        let speech = Task { try await tts.speak(sentence) }
        try await Task.sleep(for: .seconds(1))
        let start = ContinuousClock.now
        try #require(player.audioEngine).stop()
        await #expect(throws: KittenError.interrupted) { try await speech.value }
        #expect(ContinuousClock.now - start < .seconds(5))
    }

    @Test func realPlayerStops() async throws {
        let player = quietPlayer()
        let tts = try await KittenTTS(pico()) { player }
        let speech = Task { try await tts.speak(text) }
        try await Task.sleep(for: .seconds(1))
        let engine = try #require(player.audioEngine)
        let start = ContinuousClock.now
        tts.stop()
        #expect(try await speech.value.audio > .seconds(10))
        while engine.isRunning, ContinuousClock.now - start < .seconds(1) { try await Task.sleep(for: .milliseconds(2)) }
        #expect(ContinuousClock.now - start < .milliseconds(100))
        #expect(player.audioEngine == nil)
    }

    // MARK: The real one alone, with silent pieces

    @Test func playsPiecesInARow() async throws {
        let playing = try Playing()
        var returned: [Duration] = []
        for _ in 0..<5 {
            await playing.enqueue(0.4)
            returned.append(playing.time)
        }
        await playing.player.finish()
        // The third has to wait until the first has been heard.
        for (time, expected) in zip(returned + [playing.time], [0, 0, 0.4, 0.8, 1.2, 2]) {
            #expect(time >= .seconds(expected))
            #expect(time < .seconds(expected + 0.35))
        }
        #expect(!playing.interrupted.isSet)
    }

    @Test func goesOnWithThePiecesAfterAChange() async throws {
        let playing = try Playing()
        let change = Task {
            try await playing.sleep(until: 0.6)
            playing.engine.stop()
            playing.notifyOfChange()
        }
        for _ in 0..<5 { await playing.enqueue(0.4) }
        await playing.player.finish()
        try await change.value
        #expect(playing.time >= .seconds(2))
        #expect(playing.time < .seconds(3))
        #expect(!playing.interrupted.isSet)
    }

    /// The regular check, after 2 to 2.2 s, finds an engine that has stopped, and the notice comes only then.
    @Test func checkComesBeforeTheNoticeOfAChange() async throws {
        let playing = try Playing()
        for _ in 0..<2 { await playing.enqueue(1.5) }
        try await playing.sleep(until: 1.7)
        playing.engine.stop()
        try await playing.sleep(until: 2.3)
        playing.notifyOfChange()
        await playing.player.finish()
        #expect(!playing.interrupted.isSet)
        #expect(playing.time >= .seconds(3))
    }

    /// On a busy phone, the news that a piece was heard may come late, and that of the next one on time.
    @Test func lateNewsDoesNotEndTheSpeech() async throws {
        let playing = try Playing()
        await playing.enqueue(0.3)
        playing.delayNews(by: 0.5)
        for seconds in [0.2, 0.5, 1.5] { await playing.enqueue(seconds) }
        await playing.player.finish()
        #expect(!playing.interrupted.isSet)
        #expect(playing.time >= .seconds(2.5))
    }

    /// As after a suspension: the engine has dropped the last piece, and says so when it could have been heard.
    @Test func lateNewsOfADroppedPiece() async throws {
        let playing = try Playing()
        await playing.enqueue(0.2)
        playing.delayNews(by: 1)
        await playing.enqueue(0.6)
        try await playing.sleep(until: 0.5)
        playing.engine.stop()
        await playing.player.finish()
        #expect(playing.interrupted.isSet)
    }

    #if os(iOS)
    @Test func systemInterruptions() async throws {
        let headphonesGone = AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue
        let began = AVAudioSession.InterruptionType.began.rawValue
        for (name, info) in [
            (AVAudioSession.interruptionNotification, [AVAudioSessionInterruptionTypeKey: began]),
            (AVAudioSession.routeChangeNotification, [AVAudioSessionRouteChangeReasonKey: headphonesGone]),
            (AVAudioSession.mediaServicesWereResetNotification, [:]),
        ] {
            let tts = try await KittenTTS(pico()) { quietPlayer() }
            let speech = Task { try await tts.speak(sentence) }
            try await Task.sleep(for: .milliseconds(700))
            NotificationCenter.default.post(name: name, object: nil, userInfo: info)
            await #expect(throws: KittenError.interrupted) { try await speech.value }
        }
    }

    @Test(arguments: [true, false]) func audioSession(isManaged: Bool) async throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.ambient, mode: .default, options: .mixWithOthers)
        let tts = try await KittenTTS(pico()) { Player(managesAudioSession: isManaged, volume: 0.001) }
        let speech = Task { try await tts.speak(sentence) }
        try await Task.sleep(for: .seconds(1))
        for _ in ["during", "after"] {
            #expect(session.category == (isManaged ? .playback : .ambient))
            #expect(session.mode == (isManaged ? .spokenAudio : .default))
            #expect(session.categoryOptions.contains(.duckOthers) == isManaged)
            _ = try await speech.value
        }
    }
    #endif

    // MARK: Helpers

    enum Moment: CaseIterable, Sendable { case computing, full, finishing }

    /// A speech that has reached a moment. `next` is the output of the one after it.
    private func speaking(
        at moment: Moment, next: FakeOutput = FakeOutput()
    ) async throws -> (KittenTTS, FakeOutput, Task<SpeechResult, any Error>) {
        let output = FakeOutput(consumes: moment != .full, holdsFinish: true)
        let made = Flag()
        let fakes = Fakes { made.set() ? output : next }
        output.fakes = fakes
        let tts = try await fakes.open()
        let text = moment == .finishing ? sentence : text
        let speech = Task { try await tts.speak(text) }
        try await output.until {
            switch moment {
            case .computing: $0.pieces == 1
            case .full: $0.pieces == 2
            case .finishing: $0.finishing
            }
        }
        if moment == .computing { try await Task.sleep(for: .milliseconds(20)) }
        return (tts, output, speech)
    }

    private func quietPlayer() -> Player { Player(managesAudioSession: true, volume: 0.001) }

    /// It goes on to its end, or has been interrupted, in the time that it needs and 1.5 s.
    private func expectWholeSpeech(
        _ speech: Task<SpeechResult, any Error>, since start: ContinuousClock.Instant
    ) async throws {
        do {
            let result = try await speech.value
            let took = ContinuousClock.now - start
            #expect(took >= result.audio)
            #expect(took < result.audio + result.firstAudio + .milliseconds(1500))
        } catch KittenError.interrupted {
            #expect(ContinuousClock.now - start < .milliseconds(2500))
        }
    }
} }

/// A real player that has started, without a speech.
private final class Playing: @unchecked Sendable {
    let player = Player(managesAudioSession: true)
    let engine: AVAudioEngine
    let interrupted = Flag()
    let start: ContinuousClock.Instant

    init() throws {
        let (player, interrupted) = (player, interrupted)
        try player.start {
            interrupted.set()
            player.stop()
        }
        start = .now
        engine = player.audioEngine!
    }

    deinit { player.stop() }

    var time: Duration { ContinuousClock.now - start }

    func enqueue(_ seconds: Double) async {
        await player.enqueue([Float](repeating: 0, count: Int(seconds * 24_000)))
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
        let node = engine.attachedNodes.compactMap { $0 as? AVAudioPlayerNode }.first!
        let buffer = AVAudioPCMBuffer(pcmFormat: node.outputFormat(forBus: 0), frameCapacity: 240)!
        buffer.frameLength = 240
        node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { _ in
            Thread.sleep(forTimeInterval: seconds)
        }
    }
}

private final class Flag: Sendable {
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
private final class Fakes: Sendable {
    private let made = OSAllocatedUnfairLock(initialState: [FakeOutput]())
    private let make: @Sendable () -> FakeOutput

    init(_ make: @escaping @Sendable () -> FakeOutput) { self.make = make }

    var all: [FakeOutput] { made.withLock { $0 } }

    func open() async throws -> KittenTTS {
        try await KittenTTS(pico()) { [self] in
            let output = make()
            made.withLock { $0.append(output) }
            return output
        }
    }

    func first() async throws -> FakeOutput { try await number(0) }
    func second() async throws -> FakeOutput { try await number(1) }

    private func number(_ index: Int) async throws -> FakeOutput {
        try await wait { all.count > index }
        return all[index]
    }
}

struct WaitedTooLong: Error {}

/// Waits for a condition, but not forever.
func wait(until condition: () -> Bool) async throws {
    let deadline = ContinuousClock.now + .seconds(10)
    while !condition() {
        if ContinuousClock.now > deadline { throw WaitedTooLong() }
        try await Task.sleep(for: .milliseconds(1))
    }
}

/// Plays everything at once, or keeps it.
private final class FakeOutput: AudioOutput, @unchecked Sendable {
    struct State {
        var started = false
        var stopped = false
        var finishing = false
        var pieces = 0
        var samples = 0
        var onInterruption: (@Sendable () -> Void)?
        var waiting: [CheckedContinuation<Void, Never>] = []
    }

    private let state = OSAllocatedUnfairLock(initialState: State())
    private let consumes: Bool
    private let holdsFinish: Bool
    private let startError: (any Error)?
    weak var fakes: Fakes?

    init(consumes: Bool = true, holdsFinish: Bool = false, startError: (any Error)? = nil) {
        self.consumes = consumes
        self.holdsFinish = holdsFinish
        self.startError = startError
    }

    var started: Bool { state.withLock { $0.started } }
    var stopped: Bool { state.withLock { $0.stopped } }
    var pieces: Int { state.withLock { $0.pieces } }
    var samples: Int { state.withLock { $0.samples } }

    func start(onInterruption: @escaping @Sendable () -> Void) throws {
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
            return self.holdsFinish
        }
    }

    func stop() {
        state.withLock { $0.stopped = true }
        releaseAll()
    }

    func interrupt() { state.withLock { $0.onInterruption }?() }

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
