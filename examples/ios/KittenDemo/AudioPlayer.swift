import AVFoundation

/// Plays chunks of samples one after another.
final class AudioPlayer: @unchecked Sendable { // AVAudioPlayerNode takes buffers from any thread
    private let engine = AVAudioEngine()
    private let node = AVAudioPlayerNode()
    private let format = AVAudioFormat(standardFormatWithSampleRate: KittenTTS.sampleRate, channels: 1)!

    init() {
        engine.attach(node)
        engine.connect(node, to: engine.mainMixerNode, format: format)
    }

    func start() throws {
        try AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio)
        try AVAudioSession.sharedInstance().setActive(true)
        node.stop() // drops whatever is left of the last text
        try engine.start()
        node.play()
    }

    func stop() {
        node.stop()
        engine.stop()
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    func play(_ samples: [Float]) {
        node.scheduleBuffer(buffer(samples))
    }

    /// Adds a short silence. Returns once it has been played, and so everything before it, or when the player is stopped. On the main actor, like `stop`, so that a stop cannot slip in just before
    /// the silence is queued and leave this waiting.
    @MainActor func playToEnd() async {
        let silence = buffer(KittenTTS.pause)
        await withCheckedContinuation { done in
            node.scheduleBuffer(silence, completionCallbackType: .dataPlayedBack) { _ in done.resume() }
        }
    }

    private func buffer(_ samples: [Float]) -> AVAudioPCMBuffer {
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(max(samples.count, 1)))!
        buffer.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { source in
            guard let base = source.baseAddress else { return }
            buffer.floatChannelData![0].update(from: base, count: source.count)
        }
        return buffer
    }
}
