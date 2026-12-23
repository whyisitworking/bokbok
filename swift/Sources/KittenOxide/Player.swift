import AVFoundation
import os

/// Where a speech is heard. Each speech has one of its own, so that an old one cannot disturb the sound of a new one.
protocol AudioOutput: Sendable {
    func start(onInterruption: @escaping @Sendable () -> Void) throws
    /// Returns once fewer than 2 pieces are waiting, or after `stop`.
    func enqueue(_ samples: [Float]) async
    /// Returns once all has been heard and the audio session is free again, or at once after `stop`.
    func finish() async
    /// Silent at once. Releases every waiting call. Has to be called at the end too.
    func stop()
}

/// Plays pieces one right after another.
///
/// The audio engine belongs to a queue, because starting and stopping it can take long and must not hold up the
/// caller of `stop`, which may be the main thread. The waiting calls are apart from it, under a lock.
final class Player: AudioOutput, @unchecked Sendable {
    private let managesAudioSession: Bool
    private let volume: Float
    private let queue = DispatchQueue(label: "KittenOxide.Player", qos: .userInitiated)

    // MARK: Under the lock

    private struct State {
        var stopped = false
        /// Pieces that have not been heard to the end, with the one that is playing.
        var unheard = 0
        var waitingForRoom: CheckedContinuation<Void, Never>?
        var waitingForEnd: CheckedContinuation<Void, Never>?
    }

    private let state = OSAllocatedUnfairLock(initialState: State())

    // MARK: On the queue only

    private struct Piece {
        let samples: [Float]
        /// Where playing began: 0, or later after a change of the output.
        var from = 0
    }

    private var sound: (engine: AVAudioEngine, node: AVAudioPlayerNode)?
    private var observers: [any NSObjectProtocol] = []
    private var onInterruption: (@Sendable () -> Void)?
    private var holdsSession = false
    /// The first one is playing.
    private var pieces: [Piece] = []
    /// When the first piece began to play.
    private var began = ContinuousClock.now
    /// When the engine was found to have stopped by itself. It has then dropped all pieces.
    private var halted: ContinuousClock.Instant?
    /// Counts the times that everything was scheduled anew: news of an earlier time is out of date.
    private var round = 0

    private static let format = AVAudioFormat(standardFormatWithSampleRate: Double(KittenTTS.sampleRate), channels: 1)!

    init(managesAudioSession: Bool, volume: Float = 1) {
        self.managesAudioSession = managesAudioSession
        self.volume = volume
    }

    /// For the tests.
    var audioEngine: AVAudioEngine? { queue.sync { sound?.engine } }

    // MARK: AudioOutput

    func start(onInterruption: @escaping @Sendable () -> Void) throws {
        try queue.sync {
            if isStopped { return }
            #if os(iOS)
            if managesAudioSession {
                try AudioSession.acquire()
                holdsSession = true
            }
            #endif
            let (engine, node) = (AVAudioEngine(), AVAudioPlayerNode())
            sound = (engine, node)
            self.onInterruption = onInterruption
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: Self.format)
            engine.mainMixerNode.outputVolume = volume
            observe(engine)
            try engine.start()
            guard play(node, on: engine) else { return interrupt() }
            watch(since: nil)
        }
    }

    func enqueue(_ samples: [Float]) async {
        if samples.isEmpty { return }
        await withCheckedContinuation { continuation in
            let waits = state.withLock { state in
                if state.stopped { return false }
                state.unheard += 1
                guard state.unheard > 2 else { return false }
                state.waitingForRoom = continuation
                return true
            }
            if !waits { continuation.resume() }
            queue.async { self.add(samples) }
        }
    }

    func finish() async {
        await withCheckedContinuation { continuation in
            let waits = state.withLock { state in
                if state.stopped { return false }
                state.waitingForEnd = continuation
                return true
            }
            if waits { queue.async { self.finishIfHeard() } } else { continuation.resume() }
        }
    }

    func stop() {
        let waiting = state.withLock { state in
            defer { (state.waitingForRoom, state.waitingForEnd) = (nil, nil) }
            state.stopped = true
            return [state.waitingForRoom, state.waitingForEnd]
        }
        queue.async { self.tearDown() }
        waiting.forEach { $0?.resume() }
    }

    // MARK: Playing, on the queue

    private var isStopped: Bool { state.withLock { $0.stopped } }

    /// Returns false if the system has stopped the engine since it was started: `play` would then raise an exception of
    /// Objective-C, which ends the app.
    private func play(_ node: AVAudioPlayerNode, on engine: AVAudioEngine) -> Bool {
        guard engine.isRunning else { return false }
        node.play()
        return true
    }

    private func add(_ samples: [Float]) {
        if isStopped { return }
        if pieces.isEmpty { began = .now }
        pieces.append(Piece(samples: samples))
        // Otherwise `restart` does it.
        if halted == nil { schedule(pieces[pieces.count - 1]) }
    }

    private func schedule(_ piece: Piece) {
        let count = piece.samples.count - piece.from
        let buffer = AVAudioPCMBuffer(pcmFormat: Self.format, frameCapacity: AVAudioFrameCount(count))!
        buffer.frameLength = AVAudioFrameCount(count)
        piece.samples.withUnsafeBufferPointer {
            buffer.floatChannelData![0].update(from: $0.baseAddress! + piece.from, count: count)
        }
        sound?.node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self, round] _ in
            let now = ContinuousClock.now
            guard let self else { return }
            queue.async { self.ended(round: round, at: now) }
        }
    }

    /// The node says that a piece has been played back. It says so too of all that it drops when the engine stops by
    /// itself, but then the engine is not running any more.
    private func ended(round: Int, at now: ContinuousClock.Instant) {
        guard round == self.round, halted == nil, !pieces.isEmpty, let sound else { return }
        guard sound.engine.isRunning else {
            halted = now
            return
        }
        pieces.removeFirst()
        began = now
        let waiting = state.withLock { state in
            state.unheard -= 1
            return state.unheard <= 2 ? state.waitingForRoom.take() : nil
        }
        waiting?.resume()
        finishIfHeard()
    }

    /// Releases everything before `finish` returns: the app may then use the audio session for a sound of its own.
    private func finishIfHeard() {
        guard state.withLock({ $0.waitingForEnd != nil && $0.unheard == 0 }) else { return }
        tearDown()
        state.withLock { $0.waitingForEnd.take() }?.resume()
    }

    /// The output has changed, for example to Bluetooth, which stops the engine. Goes on from where it was.
    private func restart() {
        guard !isStopped, let sound else { return }
        if !pieces.isEmpty {
            // Rather a syllable twice than one lost.
            let heard = (halted ?? .now) - began - .milliseconds(200)
            let from = pieces[0].from + max(Int(heard / .seconds(1) * Double(KittenTTS.sampleRate)), 0)
            // The clock went on for far longer than the piece: the app was suspended, and nobody knows where.
            guard from < pieces[0].samples.count + KittenTTS.sampleRate else { return interrupt() }
            pieces[0].from = min(from, pieces[0].samples.count - 1)
        }
        round += 1
        halted = nil
        sound.node.stop()
        do { try sound.engine.start() } catch { return interrupt() }
        guard play(sound.node, on: sound.engine) else { return interrupt() }
        began = .now
        pieces.forEach(schedule)
    }

    /// Every 2 seconds, checks that the sound goes on. The system need not say that it stopped it: since iOS 16, it
    /// does not when it suspends the app. Without this, `finish` could then wait forever.
    ///
    /// Looks again before it gives up: the notice of a changed output, on which `restart` goes on, may be on its way.
    /// `failed` is the round of the first look. If `restart` came in between, its sound may not have moved yet.
    private func watch(since last: AVAudioFramePosition?, failed: Int? = nil) {
        queue.asyncAfter(deadline: .now() + (failed == nil ? 2 : 0.5)) { [weak self] in
            guard let self, !isStopped, let sound else { return }
            let time = sound.engine.isRunning && halted == nil ? sound.node.lastRenderTime?.sampleTime : nil
            if let time, time != last { return watch(since: time) }
            guard let failed else { return watch(since: last, failed: round) }
            failed == round ? interrupt() : watch(since: nil)
        }
    }

    private func interrupt() {
        if !isStopped { onInterruption?() }
    }

    private func tearDown() {
        observers.forEach(NotificationCenter.default.removeObserver)
        observers = []
        onInterruption = nil
        pieces = []
        sound?.node.stop()
        sound?.engine.stop()
        sound = nil
        #if os(iOS)
        if holdsSession { AudioSession.release() }
        holdsSession = false
        #endif
    }

    // MARK: News from the system

    private func observe(_ engine: AVAudioEngine) {
        // On the queue and not within the notification, where the engine must not be touched.
        observe(.AVAudioEngineConfigurationChange, of: engine) { _ in true } then: { $0.restart() }
        #if os(iOS)
        observe(AVAudioSession.interruptionNotification) {
            $0[AVAudioSessionInterruptionTypeKey] as? UInt == AVAudioSession.InterruptionType.began.rawValue
        } then: { $0.interrupt() }
        // Unplugged headphones.
        observe(AVAudioSession.routeChangeNotification) {
            $0[AVAudioSessionRouteChangeReasonKey] as? UInt
                == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue
        } then: { $0.interrupt() }
        observe(AVAudioSession.mediaServicesWereResetNotification) { _ in true } then: { $0.interrupt() }
        #endif
    }

    private func observe(
        _ name: Notification.Name, of object: AnyObject? = nil,
        if matters: @escaping @Sendable ([AnyHashable: Any]) -> Bool, then act: @escaping @Sendable (Player) -> Void
    ) {
        observers.append(NotificationCenter.default.addObserver(forName: name, object: object, queue: nil) {
            [weak self] notification in
            guard let self, matters(notification.userInfo ?? [:]) else { return }
            queue.async { act(self) }
        })
    }
}

#if os(iOS)
/// The app has one audio session, for all engines. It is released when the last speech ends.
private enum AudioSession {
    private static let users = OSAllocatedUnfairLock(initialState: 0)

    static func acquire() throws {
        try users.withLock { users in
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .spokenAudio, options: .duckOthers)
            try session.setActive(true)
            users += 1
        }
    }

    static func release() {
        users.withLock { users in
            users -= 1
            guard users == 0 else { return }
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
    }
}
#endif
