import AVFoundation

public final class Recorder: Microphone {
    /// Takes the sound of the recording that runs now. Finishing it ends the recording.
    private var sound: AsyncStream<[Float]>.Continuation?

    public init() {}

    public func isAllowed() async -> Bool { await AVCaptureDevice.requestAccess(for: .audio) }

    public func record(_ onSeconds: @escaping (Double) -> Void) async -> [Float]? {
        stop()
        let (chunks, continuation) = AsyncStream.makeStream(of: [Float].self)
        sound = continuation
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        defer {
            try? session.setActive(false, options: .notifyOthersOnDeactivation)
            // Else what is played next would come from the earpiece.
            try? session.setCategory(.playback, mode: .spokenAudio, options: [])
        }
        do {
            // Measurement leaves the voice as it is: no filters, no automatic level.
            try session.setCategory(.playAndRecord, mode: .measurement, options: [])
            try session.setActive(true)
        } catch {
            return nil
        }
        #endif
        let engine = AVAudioEngine()
        guard tap(engine.inputNode, into: continuation) else { return nil }
        defer {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        do { try engine.start() } catch { return nil }
        let observers = endOnChange(of: engine, continuation)
        defer { observers.forEach(NotificationCenter.default.removeObserver) }

        var samples: [Float] = []
        let limit = longestRecording * recordingRate
        for await chunk in chunks {
            samples += chunk.prefix(limit - samples.count)
            onSeconds(Double(samples.count) / Double(recordingRate))
            if samples.count == limit { break }
        }
        return samples.contains { $0 != 0 } ? samples : nil
    }

    public func stop() { sound?.finish() }
}

/// The first channel of the microphone at 48 kHz, in pieces of a tenth of a second. False if there is no microphone.
/// Not on the main actor, as the tap is called on an audio thread.
private nonisolated func tap(_ input: AVAudioInputNode, into sound: AsyncStream<[Float]>.Continuation) -> Bool {
    let format = input.outputFormat(forBus: 0)
    guard format.sampleRate > 0, format.channelCount > 0,
        let mono = AVAudioFormat(standardFormatWithSampleRate: Double(recordingRate), channels: 1),
        let converter = AVAudioConverter(from: format, to: mono)
    else { return false }
    converter.channelMap = [0]
    input.installTap(onBus: 0, bufferSize: AVAudioFrameCount(format.sampleRate / 10), format: format) { buffer, _ in
        let length = Double(buffer.frameLength) * mono.sampleRate / buffer.format.sampleRate
        guard let converted = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: AVAudioFrameCount(length) + 32) else {
            return
        }
        // The converter asks again until the output is full; it gets this buffer once.
        nonisolated(unsafe) var next: AVAudioPCMBuffer? = buffer
        converter.convert(to: converted, error: nil) { _, status in
            defer { next = nil }
            status.pointee = next == nil ? .noDataNow : .haveData
            return next
        }
        let samples = UnsafeBufferPointer(start: converted.floatChannelData![0], count: Int(converted.frameLength))
        // The resampler can overshoot a little; the voice maker takes -1 to 1.
        sound.yield(samples.map { min(max($0, -1), 1) })
    }
    return true
}

/// Ends the recording when the microphone changes, or a call comes: what is there counts.
private nonisolated func endOnChange(
    of engine: AVAudioEngine, _ sound: AsyncStream<[Float]>.Continuation
) -> [any NSObjectProtocol] {
    let center = NotificationCenter.default
    var observers = [
        center.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { @Sendable _ in
            sound.finish()
        }
    ]
    #if os(iOS)
    observers.append(
        center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: nil) {
            @Sendable note in
            let type = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            if type == AVAudioSession.InterruptionType.began.rawValue { sound.finish() }
        })
    #endif
    return observers
}
