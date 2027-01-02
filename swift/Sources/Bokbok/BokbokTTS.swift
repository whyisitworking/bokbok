import CBokbok
import Foundation

/// Turns English text into speech, on the device.
///
/// ```swift
/// let tts = try await BokbokTTS(BokbokModelFiles(url: URL(filePath: "/some/folder/nano")))
/// try await tts.speak("Hello there.")
/// ```
///
/// It says one text at a time: a new one ends the current one. To speak two at once, open two.
public final class BokbokTTS: Sendable {
    /// The trade between speed and fidelity. On the CPU of Apple devices the exact mode is the fastest, so all three run
    /// as that one. With ``Accelerator/gpu``, ``fast`` is the fastest: the GPU then computes the text model too.
    ///
    /// Minor versions may add cases, so a `switch` needs an `@unknown default`.
    #if hasAttribute(nonexhaustive)
    @nonexhaustive
    #endif
    public enum Precision: Sendable {
        /// Everything in 32-bit floating point.
        case exact
        /// The heaviest part in 16-bit floating point.
        case halfPrecision
        /// The fastest that the processor supports.
        case fast
    }

    /// Samples per second. The sound is mono.
    public static let sampleRate = Int(BB_SAMPLE_RATE)

    /// The licences of the library and of what it is made from. An app has to show them, for example on a screen of its
    /// settings.
    public static let licences: String = {
        guard let url = Bundle.module.url(forResource: "licences", withExtension: "txt"),
              let text = try? String(contentsOf: url, encoding: .utf8)
        else { preconditionFailure("Bokbok's resources are missing from the app") }
        return text
    }()

    /// The names of the voices. The first is the default. ``BokbokModel/voices`` tells more about them.
    public let voices: [String]

    /// What is in use now. With `cpuFallback`, it turns into ``Accelerator/cpu`` if the GPU fails on the way, as it can
    /// when the app goes to the background. To ask for the GPU again, call ``use(_:)``. Without `cpuFallback` it is also
    /// ``Accelerator/cpu`` after the GPU has failed, but nothing is spoken until a call of ``use(_:)`` succeeds.
    public var accelerator: Accelerator { engine.accelerator.inUse }

    /// Why the GPU is not in use although it was asked for, or nil if there is no such problem.
    public var acceleratorProblem: String? { engine.accelerator.problem }

    private let core: Core
    var engine: Engine { core.engine }

    /// Opens a model.
    ///
    /// - Parameters:
    ///   - files: Where the model is.
    ///   - threads: How many threads compute, 1 to 64. As many as there are fast cores is best: iPhones have two.
    ///   - precision: The trade between speed and fidelity.
    ///   - accelerator: What does the heaviest part of the work.
    ///   - cpuFallback: Whether the CPU does what the GPU cannot, also in the middle of a text: ``accelerator`` and
    ///     ``acceleratorProblem`` then tell. Without it, you get ``BokbokError/acceleratorFailed(_:)`` and decide what
    ///     to do.
    ///   - managesAudioSession: On iOS, whether ``speak(_:voice:speed:onWord:)`` activates an audio session for
    ///     speech, which lowers the sound of other apps, and releases it at the end. Turn it off if the app
    ///     has a session of its own, for example because it also records or plays music. It has no effect on macOS.
    ///
    ///     The session keeps the category `.playback`, with the mode `.spokenAudio` and the option `.duckOthers`, after
    ///     the speech too. An app that needs another one afterwards has to set it again.
    ///
    ///     If it is off, the app has to do all of this itself, and also to call ``pause()`` or ``stop()`` when the
    ///     headphones are unplugged.
    ///   - interruptions: Whether the speech ends or pauses when the system stops the sound.
    /// - Throws: ``BokbokError/modelMissing(file:)``, ``BokbokError/modelDamaged(_:)``,
    ///   ``BokbokError/acceleratorFailed(_:)``, or ``BokbokError/engine(_:)`` if the system lacks something, such as
    ///   memory. The files are probably good then.
    public convenience init(
        _ files: BokbokModelFiles, threads: Int = 2, precision: Precision = .exact, accelerator: Accelerator = .cpu,
        cpuFallback: Bool = false, managesAudioSession: Bool = true, interruptions: InterruptionBehavior = .stop
    ) async throws {
        try await self.init(
            files, threads: threads, precision: precision, accelerator: accelerator, cpuFallback: cpuFallback,
            interruptions: interruptions
        ) {
            Player(managesAudioSession: managesAudioSession)
        }
    }

    init(
        _ files: BokbokModelFiles, threads: Int = 2, precision: Precision = .exact, accelerator: Accelerator = .cpu,
        cpuFallback: Bool = false, interruptions: InterruptionBehavior = .stop, makeOutput: @escaping @Sendable () -> any AudioOutput
    ) async throws {
        let engine = try await Engine.open(accelerator: accelerator) {
            try BokbokNative(files, threads: threads, precision: precision, cpuFallback: cpuFallback)
        }
        core = Core(engine: engine, interruptions: interruptions, makeOutput: makeOutput)
        voices = engine.voices
    }

    /// Speaks a text of any length aloud, and returns when the last of it has been heard, or after ``stop()``. During a
    /// ``pause()`` it waits.
    ///
    /// Cancelling the task silences it at once. So does, on iOS, an incoming call or unplugged headphones, which throws
    /// ``BokbokError/interrupted``, or pauses with ``InterruptionBehavior/pause``. The speech does not resume by
    /// itself. It goes on in the background only if the app has the background mode for audio.
    ///
    /// When it returns after the last sound, it has released the audio session. After ``stop()``, or when it throws, it
    /// returns at once and the session is released a moment later: an app that then plays or records with a session of
    /// its own should turn off `managesAudioSession`.
    ///
    /// To highlight each word as it is heard, in a class on the main actor:
    ///
    /// ```swift
    /// let id = UUID()
    /// current = id // var current: UUID?
    /// defer { if current == id { (current, highlighted) = (nil, nil) } }
    /// try await tts.speak(text) { word in
    ///     // A word can get here after `speak` has returned, or when a newer text has taken over.
    ///     Task { @MainActor in if self.current == id { self.highlighted = word.source } }
    /// }
    /// ```
    ///
    /// - Parameters:
    ///   - text: What to say. If there is nothing to say, this returns without an error.
    ///   - voice: One of ``voices``, in upper or lower case, or nil for the first. Or a mix: `"otis+eleanor"` in equal
    ///     parts, or `"otis:70+eleanor:30"` with a proportion from 0.001 to 1000 for each.
    ///   - speed: 0.7 to 4. 1 is normal. Below 0.7, the voices would not pronounce clearly.
    ///   - onWord: Is called when a word begins to be heard, for example to highlight it. The words come in order, each
    ///     once; one that is too long for one piece comes with each of its parts. It is called one at a time, on a
    ///     background thread that all Swift tasks share, so do not block in it. That would not hold up the sound, but
    ///     the words after it, and the return of `speak`, which waits for a call that is under way.
    ///
    ///     This follows the clock of the sound output, with the delay that the system reports for it. After ``stop()``,
    ///     or when anything else ends the speech, a call that is under way or just beginning can still finish. No
    ///     others come, and none at all once `speak` has returned.
    /// - Returns: How long it was and how fast it was computed.
    /// - Throws: ``BokbokError`` for a voice or speed that does not exist, which does not end the current speech;
    ///   ``BokbokError/interrupted`` when the system stops the sound; ``BokbokError/replaced`` when a newer text takes
    ///   over; ``BokbokError/audioOutput(_:)`` when the sound cannot be played; ``BokbokError/closed`` after
    ///   ``close()``; ``BokbokError/modelDamaged(_:)`` when the damage shows only now;
    ///   ``BokbokError/acceleratorFailed(_:)`` when the GPU fails and the CPU may not take over;
    ///   ``BokbokError/engine(_:)`` for anything else that goes wrong while it computes; and `CancellationError`.
    @discardableResult
    public func speak(
        _ text: String, voice: String? = nil, speed: Float = 1, onWord: (@Sendable (SpokenWord) -> Void)? = nil
    ) async throws -> SpeechResult {
        try await core.speak(text, voice: voice, Manner(speed: speed), onWord: onWord)
    }

    /// Whether a text is being spoken. ``stream(_:voice:speed:)`` and ``save(_:to:voice:speed:)`` do not count.
    public var state: SpeechState { core.playback.state }

    /// The ``state``, and then each new one, until ``close()``. A loop that is slow gets only the latest. To show the
    /// right button, in a view of SwiftUI:
    ///
    /// ```swift
    /// .task { for await state in tts.states { self.state = state } }
    /// ```
    public var states: AsyncStream<SpeechState> { core.playback.states }

    /// Silences the speech at once, until ``resume()``. ``speak(_:voice:speed:onWord:)`` waits meanwhile; only a call
    /// of `onWord` that is under way or just beginning can still finish. Without effect if no text is being spoken. A
    /// pause before the first sound holds too. It ends with the speech: a newer text is not paused.
    ///
    /// A moment later, the audio session is released, if the engine manages it, so that the music of other apps gets
    /// louder again.
    public func pause() { core.playback.pause() }

    /// Goes on with a paused speech. Up to a fifth of a second is heard again, so that nothing is lost.
    ///
    /// - Returns: Whether it speaks again. False if nothing was paused, if it has been paused again or has ended
    ///   meanwhile, or if the system does not allow sound now, as it can be during a call. The speech then stays
    ///   paused, and the app can try again. Also false if the sound cannot be started at all: `speak` then throws
    ///   ``BokbokError/audioOutput(_:)``.
    @discardableResult
    public func resume() async -> Bool { await core.playback.resume() }

    /// Ends the current speech, also a paused one, and silences it at once: ``speak(_:voice:speed:onWord:)`` returns, an
    /// open stream ends without an error, and ``save(_:to:voice:speed:)`` throws `CancellationError`. A call of `onWord`
    /// that is under way or just beginning can still finish.
    public func stop() {
        engine.endCurrent()
    }

    /// Speaks a text of any length, piece by piece. A piece usually lasts up to 20 seconds, and is computed when it is
    /// asked for. Played one right after another, the pieces are the whole speech.
    ///
    /// The speech begins with the first step of the loop, and the loop is also what throws: ``BokbokError`` for a voice
    /// or speed that does not exist, ``BokbokError/replaced`` when a newer text takes over, ``BokbokError/closed``
    /// after ``close()``, ``BokbokError/modelDamaged(_:)`` when the damage shows only now,
    /// ``BokbokError/acceleratorFailed(_:)`` when the GPU fails and the CPU may not take over, ``BokbokError/engine(_:)``
    /// for anything else that goes wrong while it computes, and `CancellationError` when the task is cancelled. A
    /// request with an unknown voice or a wrong speed does not end the current speech.
    ///
    /// - Parameters:
    ///   - text: What to say. Text with nothing to say gives no pieces, or silence.
    ///   - voice: One of ``voices``, in upper or lower case, or nil for the first. Or a mix: `"otis+eleanor"` in equal
    ///     parts, or `"otis:70+eleanor:30"` with a proportion from 0.001 to 1000 for each.
    ///   - speed: 0.7 to 4. 1 is normal. Below 0.7, the voices would not pronounce clearly.
    public func stream(_ text: String, voice: String? = nil, speed: Float = 1) -> SpeechStream {
        SpeechStream(engine: engine, text: text, voice: voice, manner: Manner(speed: speed))
    }

    /// Speaks a text of any length into a WAV file, 24 kHz mono with 16 bits, instead of aloud. An hour takes 173 MB.
    ///
    /// Like ``stream(_:voice:speed:)``, it ends the current speech, even if it then cannot write the file, and a newer
    /// text ends it. It plays nothing and does
    /// not touch the audio session. Every piece is written once it is computed, so a long text takes no more memory
    /// than a short one.
    ///
    /// The file appears at `url` only when it is complete, and then replaces the one that was there. Until then, it is
    /// in a temporary folder on the same volume. When this throws, nothing of it is left, and what was at `url` is
    /// unchanged. In the very last instant, when the file is put in its place, ``stop()`` and a cancellation come too
    /// late: the file is there, and this returns normally.
    ///
    /// - Parameters:
    ///   - text: What to say. If there is nothing to say, the file has no samples, or silence.
    ///   - url: The file, in a folder that exists.
    ///   - voice: One of ``voices``, in upper or lower case, or nil for the first. Or a mix: `"otis+eleanor"` in equal
    ///     parts, or `"otis:70+eleanor:30"` with a proportion from 0.001 to 1000 for each.
    ///   - speed: 0.7 to 4. 1 is normal. Below 0.7, the voices would not pronounce clearly.
    /// - Returns: How long it is and how fast it was computed. `firstAudio` is the time until the first piece was
    ///   computed.
    /// - Throws: `CancellationError` when the task is cancelled and also after ``stop()``, since there is no file then;
    ///   ``BokbokError/storage(_:)`` when the file cannot be written, or would be larger than the 4 GB of the format,
    ///   which are 24 hours; ``BokbokError`` for a voice or speed that does not exist, which does not end the current
    ///   speech; ``BokbokError/replaced`` when a newer text takes over; ``BokbokError/closed`` after ``close()``;
    ///   ``BokbokError/modelDamaged(_:)`` when the damage shows only now; ``BokbokError/acceleratorFailed(_:)`` when the
    ///   GPU fails and the CPU may not take over; and ``BokbokError/engine(_:)`` for anything else that goes wrong while
    ///   it computes.
    @discardableResult
    public func save(
        _ text: String, to url: URL, voice: String? = nil, speed: Float = 1
    ) async throws -> SpeechResult {
        try await core.save(text, to: url, voice: voice, Manner(speed: speed))
    }

    /// Changes what does the heaviest part of the work, after the piece that is being computed. The speech goes on.
    /// Preparing the GPU took up to 1.4 s on an iPhone 14 Pro the first time, and up to 0.5 s from then on.
    ///
    /// Whether the CPU may take over stays as it was when opening. An app that speaks in the background of an iPhone can
    /// change to ``Accelerator/cpu`` when it goes there, and back when it returns.
    ///
    /// - Throws: ``BokbokError/acceleratorFailed(_:)`` if the GPU cannot be used and the CPU may not take over. It then
    ///   says nothing more until a call of this succeeds. ``BokbokError/closed`` after ``close()``, and
    ///   `CancellationError`.
    public func use(_ accelerator: Accelerator) async throws { try await engine.use(accelerator) }

    /// Ends the current speech and frees the memory. Returns at once: a piece that is being computed finishes in the
    /// background. Without this, the same happens once neither the engine nor a stream of it is in use.
    public func close() {
        core.close()
    }
}

/// What `speak` or `save` of ``BokbokTTS`` or ``ChatterboxTTS`` did.
public struct SpeechResult: Sendable, Equatable {
    /// The length of the speech. After ``BokbokTTS/stop()``, of the part that was ready to be played.
    public let audio: Duration
    /// How long it took to compute.
    public let computing: Duration
    /// The time from the call until the first sound was ready to be played, or, when saving, until the first piece was
    /// computed. Zero if there was nothing to say.
    public let firstAudio: Duration
}

/// Pieces of speech, with their words. Made by ``BokbokTTS/stream(_:voice:speed:)`` and
/// ``ChatterboxTTS/stream(_:voice:sampling:seed:)``. Each loop over it speaks the text anew.
public struct SpeechStream: AsyncSequence, Sendable {
    public typealias Element = SpeechPiece

    let engine: Engine
    let text: String
    let voice: String?
    let manner: Manner

    public func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(stream: self)
    }

    public struct AsyncIterator: AsyncIteratorProtocol {
        let stream: SpeechStream
        /// From the first step on.
        private(set) var request: Engine.Request?
        private var over = false

        init(stream: SpeechStream) {
            self.stream = stream
        }

        /// Computes the next piece. Returns nil at the end and after an error.
        public mutating func next() async throws -> SpeechPiece? {
            if over { return nil }
            over = true // unless there is another piece
            if request == nil {
                request = try await stream.engine.begin(text: stream.text, voice: stream.voice, stream.manner)
            }
            guard let request, let piece = try await stream.engine.next(request) else { return nil }
            over = false
            return SpeechPiece(samples: piece.samples, words: piece.words)
        }
    }
}
