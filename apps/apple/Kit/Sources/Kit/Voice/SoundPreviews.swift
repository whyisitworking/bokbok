import AVFAudio

private let mixText = "Hello. This is how I sound."

public final class SoundPreviews: Previews {
    public let playing = Live<String?>(nil)
    private let engines: any Engines
    private let player: any SpeechPlayer
    #if os(iOS)
    private let rights = DeviceRights()
    #endif
    /// Counts the calls, so that what an old one brings late is dropped.
    private var turn = 0
    private var making: Task<Void, Never>?
    private var sound: AVAudioPlayer?
    /// Held here: the sound holds its delegate weakly.
    private var end: SoundEnd?

    /// Pauses `player` before it makes a sound.
    public init(engines: any Engines, player: any SpeechPlayer) {
        (self.engines, self.player) = (engines, player)
        // The player goes on, from the lock screen or headphones too: a sample does not talk over it.
        player.state.watch { [weak self] state in
            if state.phase.isRunning, self?.playing.value != nil { self?.stop() }
        }
        #if os(iOS)
        rights.onLost = { [weak self] _ in self?.stop() }
        #endif
    }

    public func hear(_ voice: Voice, options: EngineOptions) {
        if !voice.isMix, !voice.isOwn, let file = Bundle.kitSample(voice) {
            hear(key: voice.key, file: file)
        } else {
            hear(voice, saying: mixText, options: options)
        }
    }

    public func hear(_ voice: Voice, saying text: String, options: EngineOptions) {
        let mine = begin(voice.key)
        making = Task {
            do {
                let source = try await engines.engine(for: voice, options: options).speak(text, voice: voice, speed: 1)
                var samples: [Float] = []
                while mine == turn, let piece = try await source.next() { samples += piece.samples }
                if mine == turn { play { try AVAudioPlayer(data: wav(samples, sampleRate)) } }
            } catch {
                // The sample is just not heard.
                if mine == turn { stop() }
            }
        }
    }

    public func hear(key: String, samples: [Float], sampleRate: Int) {
        _ = begin(key)
        play { try AVAudioPlayer(data: wav(samples, sampleRate)) }
    }

    public func hear(key: String, file: URL) {
        _ = begin(key)
        play { try AVAudioPlayer(contentsOf: file) }
    }

    public func stop() {
        turn += 1
        silence()
        playing.set(nil)
    }

    private func begin(_ key: String) -> Int {
        player.pause(nil)
        turn += 1
        silence()
        playing.set(key)
        return turn
    }

    private func silence() {
        making?.cancel()
        sound?.stop()
        (making, sound, end) = (nil, nil, nil)
        #if os(iOS)
        rights.giveBack()
        #endif
    }

    private func play(_ make: () throws -> AVAudioPlayer) {
        #if os(iOS)
        guard rights.take() else { return stop() }
        #endif
        // A file that is gone or may not be read is just not heard.
        guard let sound = try? make() else { return stop() }
        let mine = turn
        let end = SoundEnd { [weak self] in
            Task { @MainActor in if let self, mine == self.turn { self.stop() } }
        }
        sound.delegate = end
        (self.sound, self.end) = (sound, end)
        if !sound.play() { stop() }
    }
}

/// The system may call this on any thread.
private nonisolated final class SoundEnd: NSObject, AVAudioPlayerDelegate {
    private let done: @Sendable () -> Void

    init(_ done: @escaping @Sendable () -> Void) { self.done = done }

    func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) { done() }
    func audioPlayerDecodeErrorDidOccur(_ player: AVAudioPlayer, error: (any Error)?) { done() }
}

/// A WAV file of one channel with the samples as they are, in floating point.
private nonisolated func wav(_ samples: [Float], _ rate: Int) -> Data {
    var data = Data()
    func text(_ value: String) { data.append(contentsOf: value.utf8) }
    func short(_ value: Int) { withUnsafeBytes(of: UInt16(value).littleEndian) { data.append(contentsOf: $0) } }
    func long(_ value: Int) { withUnsafeBytes(of: UInt32(value).littleEndian) { data.append(contentsOf: $0) } }
    text("RIFF")
    long(36 + samples.count * 4)
    text("WAVEfmt ")
    long(16)
    short(3)  // floating point
    short(1)
    long(rate)
    long(rate * 4)
    short(4)
    short(32)
    text("data")
    long(samples.count * 4)
    // Arm is little-endian, as WAV is.
    samples.withUnsafeBytes { data.append(contentsOf: $0) }
    return data
}

nonisolated extension Bundle {
    /// The sample of a voice that comes with a model. Nil for mixes and own voices.
    public static func kitSample(_ voice: Voice) -> URL? {
        module.url(forResource: voice.name, withExtension: "m4a", subdirectory: "samples/\(voice.model.rawValue)")
    }
}
