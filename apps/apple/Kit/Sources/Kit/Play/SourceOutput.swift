import AVFAudio
import os

private nonisolated let rate = 24_000

/// `AVAudioEngine` with a source node that takes from a ring of one second.
public final class SourceOutput: SoundOutput {
    private let ring = Ring()
    private var engine = AVAudioEngine()
    private var source: AVAudioSourceNode
    private var changes: (any NSObjectProtocol)?
    private var isPlaying = false
    private var volume: Float = 1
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
        engine.pause()
    }

    public func flush() {
        ring.flush()
        last = 0
    }

    public func setVolume(_ volume: Double) {
        self.volume = Float(volume)
        engine.mainMixerNode.outputVolume = self.volume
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
        // If it fails, the next play() tries again.
        if isPlaying { try? engine.start() }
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

    /// For the audio thread: gives silence rather than wait.
    func pull(into out: UnsafeMutablePointer<Float>, count: Int) {
        guard os_unfair_lock_trylock(lock) else {
            out.update(repeating: 0, count: count)
            return
        }
        defer { os_unfair_lock_unlock(lock) }
        let taken = isPaused ? 0 : min(count, filled)
        let first = min(taken, capacity - start)
        out.update(from: buffer + start, count: first)
        (out + first).update(from: buffer, count: taken - first)
        (out + taken).update(repeating: 0, count: count - taken)
        start = (start + taken) % capacity
        filled -= taken
        pulled += taken
        silentSince = taken > 0 ? count - taken : silentSince + count
    }
}
