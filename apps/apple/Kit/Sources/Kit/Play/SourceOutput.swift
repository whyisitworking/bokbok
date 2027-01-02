import AVFAudio
import os

private nonisolated let rate = 24_000
/// 5 ms.
private nonisolated let fall = 120

/// `AVAudioEngine` with a source node that takes from a ring of one second.
public final class SourceOutput: SoundOutput {
    private let ring = Ring()
    private var engine = AVAudioEngine()
    private var source: AVAudioSourceNode
    private var changes: (any NSObjectProtocol)?
    private var isPlaying = false
    private var volume: Float = 1
    /// Set from a pause until the engine pauses.
    private var pausing: Task<Void, Never>?
    /// In samples. Kept from the last time the engine ran, so that a pause does not count as more being heard.
    private var latency = 0
    private var last = 0

    public init() {
        source = makeSource(ring)
        connect()
        watchEngine()
        #if os(iOS)
        _ = NotificationCenter.default.addObserver(
            forName: AVAudioSession.mediaServicesWereResetNotification, object: nil, queue: nil
        ) { @Sendable [weak self] _ in
            Task { @MainActor in self?.replaceEngine() }
        }
        #endif
    }

    public var heard: Int {
        if engine.isRunning {
            var seconds = engine.outputNode.presentationLatency
            #if os(iOS)
            seconds = max(seconds, AVAudioSession.sharedInstance().outputLatency)
            #endif
            latency = Int(seconds * Double(rate))
        }
        let (written, pulled, silentSince) = ring.counts
        // Silence that followed the last sample has pushed that much of it out of the device.
        last = max(last, min(written, pulled - max(0, latency - silentSince)))
        return last
    }

    public var room: Int { ring.room }
    public func write(_ samples: [Int16]) { ring.write(samples) }

    public func play() throws {
        pausing?.cancel()
        pausing = nil
        engine.mainMixerNode.outputVolume = volume
        ring.setPaused(false)
        do {
            if !engine.isRunning { try engine.start() }
        } catch {
            ring.setPaused(true)
            throw error
        }
        isPlaying = true
    }

    public func pause() {
        isPlaying = false
        ring.setPaused(true)
        pausing?.cancel()
        // The engine runs a little longer, so that the sound can fall to silence.
        pausing = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(30))
            guard !Task.isCancelled, let self else { return }
            pausing = nil
            engine.pause()
            engine.mainMixerNode.outputVolume = volume
        }
    }

    public func flush() {
        ring.flush()
        last = 0
    }

    public func setVolume(_ volume: Double) {
        self.volume = Float(volume)
        // After a fade the volume goes back to 1 right after the pause: that must not be heard.
        if pausing == nil { engine.mainMixerNode.outputVolume = self.volume }
    }

    private func connect() {
        if source.engine == nil { engine.attach(source) }
        engine.connect(source, to: engine.mainMixerNode, format: source.outputFormat(forBus: 0))
        engine.mainMixerNode.outputVolume = volume
    }

    private func watchEngine() {
        if let changes { NotificationCenter.default.removeObserver(changes) }
        changes = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
        ) { @Sendable [weak self] _ in
            // Not in the handler itself: the engine waits for it to return.
            Task { @MainActor in self?.restart() }
        }
    }

    private func restart() {
        connect()
        start(triesLeft: 5)
    }

    /// A new device may not be ready at once.
    private func start(triesLeft: Int) {
        guard isPlaying, !engine.isRunning else { return }
        do {
            try engine.start()
        } catch {
            guard triesLeft > 0 else { return }
            Task { [weak self] in
                try? await Task.sleep(for: .milliseconds(500))
                guard let self, !engine.isRunning else { return }
                connect()
                start(triesLeft: triesLeft - 1)
            }
        }
    }

    #if os(iOS)
    private func replaceEngine() {
        engine.stop()
        engine = AVAudioEngine()
        source = makeSource(ring)
        watchEngine()
        restart()
    }
    #endif
}

// Outside the class, so that the block is not main-actor code: it runs on the audio thread.
private nonisolated func makeSource(_ ring: Ring) -> AVAudioSourceNode {
    let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: Double(rate), channels: 1, interleaved: false)!
    return AVAudioSourceNode(format: format) { _, _, count, buffers in
        let buffer = UnsafeMutableAudioBufferListPointer(buffers)[0]
        ring.pull(into: buffer.mData!.assumingMemoryBound(to: Float.self), count: Int(count))
        return noErr
    }
}

/// One writer, on the main actor, and one reader, the audio thread.
private nonisolated final class Ring: @unchecked Sendable {
    private let capacity = rate
    private let buffer = UnsafeMutablePointer<Float>.allocate(capacity: rate)
    private let lock = UnsafeMutablePointer<os_unfair_lock>.allocate(capacity: 1)
    private var start = 0
    private var filled = 0
    private var written = 0
    private var pulled = 0
    private var silentSince = 0
    private var isPaused = true
    /// The last sample of speech that was given, and how much of its fall to zero is left. For the reader only.
    private var lastSample: Float = 0
    private var fallLeft = 0

    init() {
        buffer.initialize(repeating: 0, count: capacity)
        lock.initialize(to: os_unfair_lock())
    }

    deinit {
        buffer.deallocate()
        lock.deallocate()
    }

    private func locked<T>(_ body: () -> T) -> T {
        os_unfair_lock_lock(lock)
        defer { os_unfair_lock_unlock(lock) }
        return body()
    }

    var room: Int { locked { capacity - filled } }
    var counts: (written: Int, pulled: Int, silentSince: Int) { locked { (written, pulled, silentSince) } }
    func setPaused(_ paused: Bool) { locked { isPaused = paused } }
    func flush() { locked { (start, filled, written, pulled, silentSince) = (0, 0, 0, 0, 0) } }

    func write(_ samples: [Int16]) {
        var (end, count) = locked { ((start + filled) % capacity, min(samples.count, capacity - filled)) }
        // The reader does not touch the free part, so it is filled without the lock.
        for sample in samples.prefix(count) {
            buffer[end] = Float(sample) / 32767
            end = (end + 1) % capacity
        }
        locked {
            filled += count
            written += count
        }
    }

    /// For the audio thread. It waits for the lock, which is only held for a moment and passes on priority: giving up
    /// would leave a hole in the speech.
    func pull(into out: UnsafeMutablePointer<Float>, count: Int) {
        os_unfair_lock_lock(lock)
        defer { os_unfair_lock_unlock(lock) }
        let taken = isPaused ? 0 : min(count, filled)
        let first = min(taken, capacity - start)
        out.update(from: buffer + start, count: first)
        (out + first).update(from: buffer, count: taken - first)
        (out + taken).update(repeating: 0, count: count - taken)
        if taken > 0 { (lastSample, fallLeft) = (out[taken - 1], fall) }
        // Where the speech stops, it falls to zero instead of jumping there, which would tick.
        var at = taken
        while at < count, fallLeft > 0 {
            fallLeft -= 1
            out[at] = lastSample * Float(fallLeft) / Float(fall)
            at += 1
        }
        start = (start + taken) % capacity
        filled -= taken
        pulled += taken
        silentSince = taken > 0 ? count - taken : silentSince + count
    }
}
