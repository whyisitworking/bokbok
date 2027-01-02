import CBokbok
import Foundation

/// How ``ChatterboxTTS`` shapes the sound.
///
/// Minor versions may add cases, so a `switch` needs an `@unknown default`.
#if hasAttribute(nonexhaustive)
@nonexhaustive
#endif
public enum ChatterboxMethod: Sendable {
    /// In one step. The fastest, but some sounds come out rough.
    case fast
    /// In two steps, with what it has computed of the voice once.
    case balanced
    /// In two steps, and computes the voice anew for every piece, as the original program does. The slowest.
    case original
}

/// Turns English text into speech with Chatterbox, on the device. It speaks with more expression than the models
/// of ``BokbokTTS``, but needs more computing and more memory.
///
/// ```swift
/// let tts = try await ChatterboxTTS(ChatterboxModelFiles(url: URL(filePath: "/some/folder/chatterbox_nano")))
/// try await tts.speak("Hello there.")
/// ```
///
/// Its functions do what those of ``BokbokTTS`` with the same names do, and throw the same. There are no mixes of
/// voices, and there is only one speed. Text that consists of white space only is silent. ``addVoice(_:)`` adds voices
/// that ``ChatterboxCloningFiles`` has made from recordings.
///
/// It says one text at a time: a new one ends the current one.
public final class ChatterboxTTS: Sendable {
    /// Whether the engine runs on this device: on iPhones and iPads with an A13 or a later chip, and on all Macs with
    /// Apple silicon. If not, opening it throws.
    public static var isSupported: Bool { bb_chatterbox_is_supported() != 0 }

    /// What is in use now, as ``BokbokTTS/accelerator``.
    public var accelerator: Accelerator { engine.accelerator.inUse }

    /// Why the GPU is not in use although it was asked for, or nil if there is no such problem.
    public var acceleratorProblem: String? { engine.accelerator.problem }

    private let core: Core
    var engine: Engine { core.engine }

    /// The names of the voices: first the model's own, then the added ones. The first is the default.
    public var voices: [String] { engine.voices }

    /// Opens a model, and prepares its first voice, so that the first speech does not wait for it. What it computes for
    /// that, and of other voices when they first speak, stays in the app's Application Support folder for the next
    /// time, without a backup.
    ///
    /// - Parameters:
    ///   - files: Where the model is.
    ///   - method: The trade between speed and sound. With nil, the model's own voice speaks with
    ///     ``ChatterboxMethod/balanced``, and added ones with ``ChatterboxMethod/original``, which is truer to the
    ///     person.
    ///   - watermark: Whether the speech has Perth, a mark by Resemble AI that is hard to hear, and by which software
    ///     can tell that no person spoke.
    ///   - threads: How many threads compute, 1 to 64. As many as there are fast cores is best: iPhones have two.
    ///   - accelerator: What makes the sound. The model that chooses what to say how always runs on the CPU.
    ///   - cpuFallback: Whether the CPU does what the GPU cannot, as in ``BokbokTTS``.
    ///   - managesAudioSession: On iOS, whether ``speak(_:voice:sampling:seed:onWord:)`` activates an audio session for
    ///     speech. See ``BokbokTTS/init(_:threads:precision:managesAudioSession:interruptions:)``.
    ///   - interruptions: Whether the speech ends or pauses when the system stops the sound.
    /// - Throws: ``BokbokError/modelMissing(file:)``, ``BokbokError/modelDamaged(_:)``,
    ///   ``BokbokError/acceleratorFailed(_:)``, or ``BokbokError/engine(_:)`` if the system lacks something, such as
    ///   memory, or if ``isSupported`` is false.
    public convenience init(
        _ files: ChatterboxModelFiles, method: ChatterboxMethod? = nil, watermark: Bool = true, threads: Int = 2,
        accelerator: Accelerator = .cpu, cpuFallback: Bool = false, managesAudioSession: Bool = true,
        interruptions: InterruptionBehavior = .stop
    ) async throws {
        try await self.init(
            files, method: method, watermark: watermark, threads: threads, accelerator: accelerator,
            cpuFallback: cpuFallback, interruptions: interruptions
        ) {
            Player(managesAudioSession: managesAudioSession)
        }
    }

    init(
        _ files: ChatterboxModelFiles, method: ChatterboxMethod? = nil, watermark: Bool = true, threads: Int = 2,
        accelerator: Accelerator = .cpu, cpuFallback: Bool = false, interruptions: InterruptionBehavior = .stop,
        prepared: URL = ChatterboxNative.preparedVoices, makeOutput: @escaping @Sendable () -> any AudioOutput
    ) async throws {
        let engine = try await Engine.open(accelerator: accelerator) {
            try ChatterboxNative(
                files, threads: threads, method: method, watermark: watermark, cpuFallback: cpuFallback,
                prepared: prepared)
        }
        core = Core(engine: engine, interruptions: interruptions, makeOutput: makeOutput)
    }

    /// Speaks a text of any length aloud, and returns when the last of it has been heard, or after ``stop()``. As
    /// ``BokbokTTS/speak(_:voice:speed:onWord:)``.
    ///
    /// The same text, voice, sampling and seed give the same speech on the same device.
    ///
    /// - Parameters:
    ///   - text: What to say. If there is nothing to say, this returns without an error.
    ///   - voice: One of ``voices``, in upper or lower case, or nil for the first.
    ///   - sampling: How freely the model chooses. Values out of range throw ``BokbokError/engine(_:)``, which also
    ///     ends the current speech.
    ///   - seed: Another one is another way to say the same.
    ///   - onWord: Is called when a word begins to be heard. The times are estimates: in our test, the word shown was
    ///     the one heard 88.5% of the time.
    /// - Returns: How long it was and how fast it was computed.
    @discardableResult
    public func speak(
        _ text: String, voice: String? = nil, sampling: ChatterboxSampling = .init(), seed: UInt64 = 0,
        onWord: (@Sendable (SpokenWord) -> Void)? = nil
    ) async throws -> SpeechResult {
        try await core.speak(text, voice: voice, Manner(sampling: sampling, seed: seed), onWord: onWord)
    }

    /// Whether a text is being spoken. ``stream(_:voice:sampling:seed:)`` and ``save(_:to:voice:sampling:seed:)`` do
    /// not count.
    public var state: SpeechState { core.playback.state }

    /// The ``state``, and then each new one, until ``close()``. As ``BokbokTTS/states``.
    public var states: AsyncStream<SpeechState> { core.playback.states }

    /// Silences the speech at once, until ``resume()``. As ``BokbokTTS/pause()``.
    public func pause() { core.playback.pause() }

    /// Goes on with a paused speech. As ``BokbokTTS/resume()``.
    ///
    /// - Returns: Whether it speaks again.
    @discardableResult
    public func resume() async -> Bool { await core.playback.resume() }

    /// Ends the current speech, also a paused one, and silences it at once. As ``BokbokTTS/stop()``.
    public func stop() {
        engine.endCurrent()
    }

    /// Speaks a text of any length, piece by piece: samples at ``BokbokTTS/sampleRate``, and the words in them. As
    /// ``BokbokTTS/stream(_:voice:speed:)``. A piece can last up to 41 seconds.
    ///
    /// - Parameters:
    ///   - text: What to say.
    ///   - voice: One of ``voices``, in upper or lower case, or nil for the first.
    ///   - sampling: How freely the model chooses.
    ///   - seed: Another one is another way to say the same.
    public func stream(
        _ text: String, voice: String? = nil, sampling: ChatterboxSampling = .init(), seed: UInt64 = 0
    ) -> SpeechStream {
        SpeechStream(engine: engine, text: text, voice: voice, manner: Manner(sampling: sampling, seed: seed))
    }

    /// Speaks a text of any length into a WAV file, 24 kHz mono with 16 bits, instead of aloud. As
    /// ``BokbokTTS/save(_:to:voice:speed:)``.
    ///
    /// - Parameters:
    ///   - text: What to say.
    ///   - url: The file, in a folder that exists.
    ///   - voice: One of ``voices``, in upper or lower case, or nil for the first.
    ///   - sampling: How freely the model chooses.
    ///   - seed: Another one is another way to say the same.
    /// - Returns: How long it is and how fast it was computed.
    @discardableResult
    public func save(
        _ text: String, to url: URL, voice: String? = nil, sampling: ChatterboxSampling = .init(), seed: UInt64 = 0
    ) async throws -> SpeechResult {
        try await core.save(text, to: url, voice: voice, Manner(sampling: sampling, seed: seed))
    }

    /// Changes what makes the sound, as ``BokbokTTS/use(_:)``: also in the middle of a text, from the next piece on.
    ///
    /// - Throws: ``BokbokError/acceleratorFailed(_:)``, ``BokbokError/closed`` after ``close()``, and
    ///   `CancellationError`.
    public func use(_ accelerator: Accelerator) async throws {
        try await engine.use(accelerator)
    }

    /// Adds the voice of a file from ``ChatterboxCloningFiles/makeVoice(samples:sampleRate:name:to:)``, until
    /// ``close()``. ``voices`` then has its name. The file is read at once and not needed any more.
    ///
    /// A voice that was added before under the same name is replaced. If it is speaking, that speech ends as by
    /// ``stop()``. Other speech goes on.
    ///
    /// This waits for the piece that is being computed. Cancelling the task has no effect once it waits.
    ///
    /// - Throws: ``BokbokError/engine(_:)`` if the file cannot be read, is not a voice, or has the name of one of the
    ///   model's own voices; ``BokbokError/closed`` after ``close()``; and `CancellationError`.
    public func addVoice(_ url: URL) async throws {
        guard url.isFileURL else { throw BokbokError.engine("\(url) is not a file URL") }
        try await engine.changeVoices { try ($0 as! ChatterboxNative).addVoice(at: url) }
    }

    /// Forgets an added voice, and deletes what was computed of it. Delete its file yourself.
    ///
    /// If it is speaking, that speech ends as by ``stop()``. Other speech goes on. This waits for the piece that is
    /// being computed. Cancelling the task has no effect once it waits.
    ///
    /// - Parameter name: One of ``voices``, in upper or lower case, but not the model's own.
    /// - Throws: ``BokbokError/unknownVoice(_:)``; ``BokbokError/engine(_:)`` for the model's own voice;
    ///   ``BokbokError/storage(_:)`` if what was computed of it cannot be deleted, and the voice is then still there;
    ///   ``BokbokError/closed`` after ``close()``; and `CancellationError`.
    public func removeVoice(_ name: String) async throws {
        try await engine.changeVoices { try ($0 as! ChatterboxNative).removeVoice(name) }
    }

    /// Ends the current speech and frees the memory. Returns at once: a piece that is being computed finishes in the
    /// background. Without this, the same happens once neither the engine nor a stream of it is in use.
    public func close() {
        core.close()
    }
}
