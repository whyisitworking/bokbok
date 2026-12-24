import AVFoundation
import os

/// Where a speech is heard. Each speech has one of its own, so that an old one cannot disturb the sound of a new one.
protocol AudioOutput: Sendable {
    /// Throws ``AudioSession/Refused`` if the system allows no sound now. After a `pause`, `resume` can then try again.
    ///
    /// `onInterruption` is called when the sound has stopped, or cannot go on: with a message if `resume` cannot repair
    /// that.
    func start(onInterruption: @escaping @Sendable (String?) -> Void) throws
    /// Returns once fewer than 2 pieces are waiting, or after `stop`.
    func enqueue(_ samples: [Float]) async
    /// Returns once all has been heard and the audio session is free again, or at once after `stop`.
    func finish() async
    /// How many samples of the speech have been heard, without the silence between pieces that came late. It may go
    /// back a little when the output has changed. Nil while the sound has not begun or has stopped, and at once after
    /// `stop`. One call at a time.
    func heard() async -> Int?
    /// Silent at once, until `resume`: `finish` waits, `enqueue` too once it is full, and `heard` returns nil. Can come
    /// before `start`, and again without effect. Returns at once.
    func pause()
    /// Goes on a little before where the sound stopped, and then says whether it could. Otherwise the system refuses the
    /// sound, also before `start`, and it stays paused; or it has failed, which `onInterruption` has said before.
    /// Returns at once, and calls `done` later, always.
    func resume(_ done: @escaping @Sendable (Bool) -> Void)
    /// Silent at once. Releases every waiting call. Has to be called at the end too.
    func stop()
}

/// Plays pieces one right after another.
///
/// The audio engine belongs to a queue, because starting and stopping it can take long and must not hold up the
/// caller of `stop`, which may be the main thread. The waiting calls are apart from it, under a lock.
final class Player: AudioOutput, @unchecked Sendable {
    private let managesAudioSession: Bool
    private let session: AudioSession?
    private let volume: Float
    private let extraLatency: Double
    private let startEngine: @Sendable (AVAudioEngine) throws -> Void
    let queue = DispatchQueue(label: "KittenOxide.Player", qos: .userInitiated) // the tests keep it busy

    // MARK: Under the lock

    private struct State {
        var stopped = false
        /// Pieces that have not been heard to the end, with the one that is playing.
        var unheard = 0
        var waitingForRoom: CheckedContinuation<Void, Never>?
        var waitingForEnd: CheckedContinuation<Void, Never>?
        var waitingForClock: CheckedContinuation<Int?, Never>?
    }

    private let state = OSAllocatedUnfairLock(initialState: State())

    // MARK: On the queue only

    private struct Piece {
        let samples: [Float]
        /// Where it begins in the speech.
        let offset: Int
        /// Where playing began: 0, or later after a change of the output.
        var from = 0
        /// When it does, by the clock of the node.
        var starts = 0
        /// When it was given to the node.
        var given = ContinuousClock.now
    }

    private var sound: (engine: AVAudioEngine, node: AVAudioPlayerNode)?
    private var observers: [any NSObjectProtocol] = []
    private var onInterruption: (@Sendable (String?) -> Void)?
    /// Also before `start`, after a `resume`.
    private var holdsSession = false
    /// The first one is playing.
    private var pieces: [Piece] = []
    /// When the first piece began to play, before the latency of the device.
    private var began = ContinuousClock.now
    /// That latency, from when something was scheduled last while the engine ran: once the output has changed, which
    /// stops the engine, it could be that of the new one.
    private var latency = Duration.zero
    /// When the engine was found to have stopped by itself. It has then dropped all pieces.
    private var halted: ContinuousClock.Instant?
    /// Counts the times that everything was scheduled anew: news of an earlier time is out of date.
    private var round = 0
    /// The samples of all pieces so far.
    private var added = 0
    /// Until when the node has something to play, by its clock. That runs on when it has not.
    private var scheduled = 0
    /// Paused. There is no `sound` then: this gives the audio session back, and a pause may last until the output has
    /// changed or the app has been suspended.
    private var held = false
    /// How many samples have been heard for sure. Looked up often, since the engine cannot tell once it has stopped.
    private var known = 0
    /// From where it goes on after it has failed.
    private var failedAt: Int?
    /// It has failed, and the pause for that is on its way. What comes until then belongs to the same failure.
    private var failing = false

    private static let format = AVAudioFormat(standardFormatWithSampleRate: Double(KittenTTS.sampleRate), channels: 1)!

    /// The tests pretend with `extraLatency`, in seconds, that the device is slow, and have a `session` and a
    /// `startEngine` of their own.
    init(
        managesAudioSession: Bool, volume: Float = 1, extraLatency: Double = 0, session: AudioSession? = .system,
        startEngine: @escaping @Sendable (AVAudioEngine) throws -> Void = { try $0.start() }
    ) {
        self.managesAudioSession = managesAudioSession
        self.session = managesAudioSession ? session : nil
        self.volume = volume
        self.extraLatency = extraLatency
        self.startEngine = startEngine
    }

    /// For the tests.
    var audioEngine: AVAudioEngine? { queue.sync { sound?.engine } }

    // MARK: AudioOutput

    func start(onInterruption: @escaping @Sendable (String?) -> Void) throws {
        try queue.sync {
            if isStopped { return }
            self.onInterruption = onInterruption
            if !held, try !open() { fail() }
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

    func heard() async -> Int? {
        await withCheckedContinuation { continuation in
            let waits = state.withLock { state in
                if state.stopped { return false }
                precondition(state.waitingForClock == nil, "two calls at once for the clock")
                state.waitingForClock = continuation
                return true
            }
            guard waits else { return continuation.resume(returning: nil) }
            queue.async {
                let position = self.position()
                self.state.withLock { $0.waitingForClock.take() }?.resume(returning: position)
            }
        }
    }

    func pause() { queue.async { self.hold() } }

    func resume(_ done: @escaping @Sendable (Bool) -> Void) {
        queue.async {
            done(self.goOn())
            self.finishIfHeard()
        }
    }

    func stop() {
        let (waiting, asking) = state.withLock { state in
            defer { (state.waitingForRoom, state.waitingForEnd) = (nil, nil) }
            state.stopped = true
            return ([state.waitingForRoom, state.waitingForEnd], state.waitingForClock.take())
        }
        queue.async { self.tearDown() }
        waiting.forEach { $0?.resume() }
        asking?.resume(returning: nil)
    }

    // MARK: Playing, on the queue

    private var isStopped: Bool { state.withLock { $0.stopped } }

    /// Takes the audio session, and starts an engine. Returns false if the system has stopped that at once.
    private func open() throws -> Bool {
        failing = false
        try takeSession()
        let (engine, node) = (AVAudioEngine(), AVAudioPlayerNode())
        sound = (engine, node)
        engine.attach(node)
        engine.connect(node, to: engine.mainMixerNode, format: Self.format)
        engine.mainMixerNode.outputVolume = volume
        observe(engine)
        do { try startEngine(engine) } catch let error as NSError where error.code == Self.insufficientPriority {
            throw AudioSession.Refused(message: error.localizedDescription)
        }
        guard Self.play(node, on: engine) else { return false }
        watch(engine, since: nil)
        follow(engine)
        return true
    }

    /// `AVAudioSession.ErrorCode.insufficientPriority`, which a Mac does not have: “!pri”, for example during a call.
    private static let insufficientPriority = 0x2170_7269

    /// Also if it holds it already: a call may have ended it since.
    private func takeSession() throws {
        try session?.take(holdsSession)
        holdsSession = session != nil
    }

    /// Ends the sound, and gives the audio session back. The pieces stay.
    private func closeSound() {
        observers.forEach(NotificationCenter.default.removeObserver)
        observers = []
        round += 1
        halted = nil
        scheduled = 0
        sound?.node.stop()
        sound?.engine.stop()
        sound = nil
        if holdsSession { session?.release() }
        holdsSession = false
    }

    private func hold() {
        if held || isStopped { return }
        held = true
        failing = false
        // Rather a syllable twice than one lost: what is on its way to the ear is gone. The clock is a little off, and
        // `known` a little old if the engine has stopped by itself.
        known = max(known, position() ?? 0)
        let from = known - KittenTTS.sampleRate / 10
        for index in pieces.indices {
            let piece = pieces[index]
            pieces[index].from = min(max(from - piece.offset, 0), piece.samples.count - 1)
        }
        closeSound()
    }

    /// Returns whether it is not paused any more.
    private func goOn() -> Bool {
        if isStopped { return false }
        guard held else { return true }
        do {
            if let onInterruption {
                guard try open() else {
                    closeSound()
                    onInterruption(Self.stops)
                    return false
                }
                began = .now
                pieces.indices.forEach(schedule)
            } else {
                // `start` opens it. Whether the system allows sound can be said now.
                try takeSession()
            }
        } catch {
            closeSound()
            if !(error is AudioSession.Refused) { onInterruption?(error.localizedDescription) }
            return false
        }
        held = false
        return true
    }

    /// Returns false if the system has stopped the engine since it was started: `play` would then raise an exception of
    /// Objective-C, which ends the app.
    ///
    /// Since version 27 of the systems, there is a function that throws an error instead. Before that, the engine could
    /// still stop between the look at it and `play`; Apple documents no way to rule that out.
    static func play(_ node: AVAudioPlayerNode, on engine: AVAudioEngine) -> Bool {
        // This looks at the compiler, since nothing tells the SDK: it assumes the one that Xcode 27 ships with it.
        #if compiler(>=6.4)
        if #available(iOS 27, macOS 27, *) { return (try? node.playAudio()) != nil }
        #endif
        guard engine.isRunning else { return false }
        node.play()
        return true
    }

    private func add(_ samples: [Float]) {
        if isStopped { return }
        if pieces.isEmpty { began = .now }
        pieces.append(Piece(samples: samples, offset: added))
        added += samples.count
        // Otherwise `restart` or `goOn` does it.
        if halted == nil, !held { schedule(pieces.count - 1) }
    }

    private func schedule(_ index: Int) {
        let piece = pieces[index]
        let count = piece.samples.count - piece.from
        let buffer = AVAudioPCMBuffer(pcmFormat: Self.format, frameCapacity: AVAudioFrameCount(count))!
        buffer.frameLength = AVAudioFrameCount(count)
        piece.samples.withUnsafeBufferPointer {
            buffer.floatChannelData![0].update(from: $0.baseAddress! + piece.from, count: count)
        }
        sound?.node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self, round] _ in
            let now = ContinuousClock.now
            guard let self else { return }
            guard extraLatency > 0 else { return queue.async { self.ended(round: round, at: now) } }
            // A slow device plays it back later.
            queue.asyncAfter(deadline: .now() + extraLatency) { self.ended(round: round, at: .now) }
        }
        // Right after the one before, or about now if that is over: the node says no more than “in the very near
        // future”. On a Mac it was this time, read after the call. If it is one buffer later, so is the sound.
        if let sound, sound.engine.isRunning { latency = .seconds(latency(of: sound.node)) }
        pieces[index].given = .now
        pieces[index].starts = max(scheduled, rendered.map { Int($0.sampleTime) } ?? 0)
        scheduled = pieces[index].starts + count
    }

    /// The last time for which the node made sound, by its own clock, which begins at 0 with `play`. Its host time is
    /// when the device gets that sound, usually a little ahead of now.
    private var rendered: AVAudioTime? {
        guard halted == nil, let sound, sound.engine.isRunning,
              let time = sound.node.lastRenderTime, time.isSampleTimeValid, time.isHostTimeValid
        else { return nil }
        return sound.node.playerTime(forNodeTime: time)
    }

    /// From the node to the ear, in seconds. Bluetooth, for example, can take a fifth of a second. It has to be asked
    /// for each time, since it changes with the output.
    private func latency(of node: AVAudioPlayerNode) -> Double { node.outputPresentationLatency + extraLatency }

    /// For `heard`.
    private func position() -> Int? {
        guard let sound else { return nil }
        guard let last = pieces.last else { return added > 0 ? added : nil }
        guard let rendered else { return nil }
        let since = AVAudioTime.seconds(forHostTime: mach_absolute_time())
            - AVAudioTime.seconds(forHostTime: rendered.hostTime) - latency(of: sound.node)
        // If the device has stopped without a word, its sound does not go on either.
        let now = Int(rendered.sampleTime) + Int(min(since, 0.1) * rendered.sampleRate)
        let piece = pieces.first { now < $0.starts + $0.samples.count - $0.from } ?? last
        return piece.offset + min(piece.from + now - piece.starts, piece.samples.count)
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
        // The next one began right after it, or later if the node had run dry before it came.
        began = max(now - latency, pieces.first?.given ?? now)
        let waiting = state.withLock { state in
            state.unheard -= 1
            return state.unheard <= 2 ? state.waitingForRoom.take() : nil
        }
        waiting?.resume()
        finishIfHeard()
    }

    /// Releases everything before `finish` returns: the app may then use the audio session for a sound of its own.
    private func finishIfHeard() {
        guard state.withLock({ $0.waitingForEnd != nil && $0.unheard == 0 }), !held else { return }
        tearDown()
        state.withLock { $0.waitingForEnd.take() }?.resume()
    }

    /// The output has changed, for example to Bluetooth, which stops the engine. Goes on from where it was.
    private func restart() {
        guard !isStopped, !failing, let sound else { return }
        if !pieces.isEmpty {
            // Rather a syllable twice than one lost: what is on its way to the ear is gone, and a little more.
            let heard = (halted ?? .now) - began - latency - .milliseconds(200)
            let from = pieces[0].from + max(Int(heard / .seconds(1) * Double(KittenTTS.sampleRate)), 0)
            // The clock went on for far longer than the piece: the app was suspended, and nobody knows where.
            guard from < pieces[0].samples.count + KittenTTS.sampleRate else { return interrupt() }
            pieces[0].from = min(from, pieces[0].samples.count - 1)
        }
        round += 1
        halted = nil
        sound.node.stop()
        do { try startEngine(sound.engine) } catch { return fail() }
        guard Self.play(sound.node, on: sound.engine) else { return fail() }
        began = .now
        scheduled = 0
        pieces.indices.forEach(schedule)
    }

    /// Every 50 ms, looks how much has been heard, for `hold`.
    private func follow(_ engine: AVAudioEngine) {
        queue.asyncAfter(deadline: .now() + 0.05) { [weak self, weak engine] in
            guard let self, let engine, sound?.engine === engine else { return }
            known = max(known, position() ?? 0)
            follow(engine)
        }
    }

    /// Every 2 seconds, checks that the sound goes on. The system need not say that it stopped it: since iOS 16, it
    /// does not when it suspends the app. Without this, `finish` could then wait forever.
    ///
    /// Looks again before it gives up: the notice of a changed output, on which `restart` goes on, may be on its way.
    /// `failed` is the round of the first look. If `restart` came in between, its sound may not have moved yet.
    private func watch(_ engine: AVAudioEngine, since last: AVAudioFramePosition?, failed: Int? = nil) {
        queue.asyncAfter(deadline: .now() + (failed == nil ? 2 : 0.5)) { [weak self, weak engine] in
            // Not after a pause, which gets another engine.
            guard let self, let engine, !isStopped, let sound, sound.engine === engine else { return }
            let time = sound.engine.isRunning && halted == nil ? sound.node.lastRenderTime?.sampleTime : nil
            if let time, time != last { return watch(engine, since: time) }
            guard let failed else { return watch(engine, since: last, failed: round) }
            failed == round ? fail() : watch(engine, since: nil)
        }
    }

    /// The system has stopped the sound.
    private func interrupt() {
        if !isStopped { onInterruption?(nil) }
    }

    private static let stops = "The sound stops again and again."

    /// The sound has stopped, and nobody said why. If it has hardly played since the last time, `resume` is no help.
    private func fail() {
        if isStopped || failing { return }
        failing = true
        known = max(known, position() ?? 0)
        if let failedAt, known - failedAt < KittenTTS.sampleRate / 2 {
            onInterruption?(Self.stops)
        } else {
            failedAt = known - KittenTTS.sampleRate / 10 // as `hold`
            onInterruption?(nil)
        }
    }

    private func tearDown() {
        closeSound()
        onInterruption = nil
        pieces = []
    }

    // MARK: News from the system

    private func observe(_ engine: AVAudioEngine) {
        // On the queue and not within the notification, where the engine must not be touched.
        observe(engine, .AVAudioEngineConfigurationChange, of: engine) { _ in true } then: { $0.restart() }
        #if os(iOS)
        observe(engine, AVAudioSession.interruptionNotification) {
            $0[AVAudioSessionInterruptionTypeKey] as? UInt == AVAudioSession.InterruptionType.began.rawValue
        } then: { $0.interrupt() }
        // Unplugged headphones. An app with a session of its own has to decide what they mean.
        if managesAudioSession {
            observe(engine, AVAudioSession.routeChangeNotification) {
                $0[AVAudioSessionRouteChangeReasonKey] as? UInt
                    == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue
            } then: { $0.interrupt() }
        }
        observe(engine, AVAudioSession.mediaServicesWereResetNotification) { _ in true } then: { $0.interrupt() }
        #endif
    }

    private func observe(
        _ engine: AVAudioEngine, _ name: Notification.Name, of object: AnyObject? = nil,
        if matters: @escaping @Sendable ([AnyHashable: Any]) -> Bool, then act: @escaping @Sendable (Player) -> Void
    ) {
        observers.append(NotificationCenter.default.addObserver(forName: name, object: object, queue: nil) {
            [weak self, weak engine] notification in
            guard let self, let engine, matters(notification.userInfo ?? [:]) else { return }
            // Not if there is another engine by then, after a pause.
            queue.async { if self.sound?.engine === engine { act(self) } }
        })
    }
}

/// How a player takes and releases the audio session of the app.
struct AudioSession: Sendable {
    /// The system allows no sound now, for example during a call.
    struct Refused: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    /// Activates it. The argument says whether the player holds it already.
    let take: @Sendable (Bool) throws -> Void
    let release: @Sendable () -> Void

    #if os(iOS)
    /// The app has one, for all engines. It is released when the last speech ends.
    static let system: AudioSession? = AudioSession { isHeld in
        try users.withLock { users in
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .spokenAudio, options: .duckOthers)
            do { try session.setActive(true) } catch { throw Refused(message: error.localizedDescription) }
            if !isHeld { users += 1 }
        }
    } release: {
        users.withLock { users in
            users -= 1
            guard users == 0 else { return }
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
    }

    private static let users = OSAllocatedUnfairLock(initialState: 0)

    /// For the tests.
    static var isFree: Bool { users.withLock { $0 == 0 } }
    #else
    /// A Mac has none.
    static let system: AudioSession? = nil
    #endif
}
