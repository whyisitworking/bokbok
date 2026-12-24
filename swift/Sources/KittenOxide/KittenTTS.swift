import Foundation
import os

/// Turns English text into speech, on the device.
///
/// ```swift
/// let tts = try await KittenTTS(KittenModelFiles(url: URL(filePath: "/some/folder/nano")))
/// try await tts.speak("Hello there.")
/// ```
///
/// It says one text at a time: a new one ends the current one. To speak two at once, open two.
public final class KittenTTS: Sendable {
    /// The trade between speed and fidelity. On Apple devices the exact mode is the fastest, so all three run as
    /// that one.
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
    public static let sampleRate = 24_000

    /// The licences of the library and of what it is made from. An app has to show them, for example on a screen of its
    /// settings.
    public static let licences: String = {
        guard let url = Bundle.module.url(forResource: "licences", withExtension: "txt"),
              let text = try? String(contentsOf: url, encoding: .utf8)
        else { preconditionFailure("KittenOxide's resources are missing from the app") }
        return text
    }()

    /// The names of the voices. The first is the default. ``KittenModel/voices`` tells more about them.
    public let voices: [String]

    let engine: Engine
    private let playback = Playback()
    private let interruptions: InterruptionBehavior
    private let makeOutput: @Sendable () -> any AudioOutput

    /// Opens a model.
    ///
    /// - Parameters:
    ///   - files: Where the model is.
    ///   - threads: How many threads compute, 1 to 64. As many as there are fast cores is best: iPhones have two.
    ///   - precision: The trade between speed and fidelity.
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
    /// - Throws: ``KittenError/modelMissing(file:)``, ``KittenError/modelDamaged(_:)``, or ``KittenError/engine(_:)``
    ///   if the system lacks something, such as memory. The files are probably good then.
    public convenience init(
        _ files: KittenModelFiles, threads: Int = 2, precision: Precision = .exact, managesAudioSession: Bool = true,
        interruptions: InterruptionBehavior = .stop
    ) async throws {
        try await self.init(files, threads: threads, precision: precision, interruptions: interruptions) {
            Player(managesAudioSession: managesAudioSession)
        }
    }

    init(
        _ files: KittenModelFiles, threads: Int = 2, precision: Precision = .exact,
        interruptions: InterruptionBehavior = .stop, makeOutput: @escaping @Sendable () -> any AudioOutput
    ) async throws {
        engine = try await Engine.open(files, threads: threads, precision: precision)
        voices = engine.voices
        self.interruptions = interruptions
        self.makeOutput = makeOutput
    }

    /// Speaks a text of any length aloud, and returns when the last of it has been heard, or after ``stop()``. During a
    /// ``pause()`` it waits.
    ///
    /// Cancelling the task silences it at once. So does, on iOS, an incoming call or unplugged headphones, which throws
    /// ``KittenError/interrupted``, or pauses with ``InterruptionBehavior/pause``. The speech does not resume by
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
    /// - Throws: ``KittenError`` for a voice or speed that does not exist, which does not end the current speech;
    ///   ``KittenError/interrupted`` when the system stops the sound; ``KittenError/replaced`` when a newer text takes
    ///   over; ``KittenError/audioOutput(_:)`` when the sound cannot be played; ``KittenError/closed`` after
    ///   ``close()``; ``KittenError/modelDamaged(_:)`` when the damage shows only now; ``KittenError/engine(_:)`` for
    ///   anything else that goes wrong while it computes; and `CancellationError`.
    @discardableResult
    public func speak(
        _ text: String, voice: String? = nil, speed: Float = 1, onWord: (@Sendable (SpokenWord) -> Void)? = nil
    ) async throws -> SpeechResult {
        let called = ContinuousClock.now
        let speech = Speech(output: makeOutput(), playback: playback)
        defer { playback.end(speech) } // also if it did not begin
        return try await withTaskCancellationHandler {
            let request: Engine.Request
            do {
                request = try await engine.begin(text: text, voice: voice, speed: speed) { [playback] in
                    playback.begin(speech)
                } onEnd: { speech.end($0) }
            } catch {
                speech.end(.failure(error)) // an early `resume` may have taken the audio session
                throw error
            }
            defer { engine.end(request) }
            var (samples, computing) = (0, Duration.zero)
            var firstAudio: Duration?
            // Ends with this scope, whatever ends that.
            async let telling: Void = speech.tell(onWord)
            do {
                while let piece = try await engine.next(request), !speech.hasEnded {
                    if firstAudio == nil {
                        do {
                            try speech.start { [weak speech, engine, playback, interruptions] failure in
                                guard let speech else { return }
                                if failure == nil, interruptions == .pause { return playback.pause(speech) }
                                speech.end(.failure(failure.map(KittenError.audioOutput) ?? .interrupted))
                                engine.end(request)
                            }
                        } catch is AudioSession.Refused where interruptions == .pause {
                            playback.pause(speech)
                        } catch {
                            throw KittenError.audioOutput(error.localizedDescription)
                        }
                        firstAudio = ContinuousClock.now - called
                    }
                    computing += piece.computing
                    samples += piece.samples.count
                    speech.expect(piece.words)
                    await speech.output.enqueue(piece.samples)
                }
                if firstAudio != nil { await speech.output.finish() }
                speech.expectNoMore()
                if !speech.hasEnded { await telling }
            } catch {
                speech.end(.failure(error))
            }
            // Without effect if something has ended it before.
            try speech.end(.success(())).get()
            return SpeechResult(
                audio: .seconds(Double(samples) / Double(Self.sampleRate)), computing: computing,
                firstAudio: firstAudio ?? .zero)
        } onCancel: {
            speech.end(.failure(CancellationError()))
        }
    }

    /// Whether a text is being spoken. ``stream(_:voice:speed:)`` and ``save(_:to:voice:speed:)`` do not count.
    public var state: SpeechState { playback.state }

    /// The ``state``, and then each new one, until ``close()``. A loop that is slow gets only the latest. To show the
    /// right button, in a view of SwiftUI:
    ///
    /// ```swift
    /// .task { for await state in tts.states { self.state = state } }
    /// ```
    public var states: AsyncStream<SpeechState> { playback.states }

    /// Silences the speech at once, until ``resume()``. ``speak(_:voice:speed:onWord:)`` waits meanwhile; only a call
    /// of `onWord` that is under way or just beginning can still finish. Without effect if no text is being spoken. A
    /// pause before the first sound holds too. It ends with the speech: a newer text is not paused.
    ///
    /// A moment later, the audio session is released, if the engine manages it, so that the music of other apps gets
    /// louder again.
    public func pause() { playback.pause() }

    /// Goes on with a paused speech. Up to a fifth of a second is heard again, so that nothing is lost.
    ///
    /// - Returns: Whether it speaks again. False if nothing was paused, if it has been paused again or has ended
    ///   meanwhile, or if the system does not allow sound now, as it can be during a call. The speech then stays
    ///   paused, and the app can try again. Also false if the sound cannot be started at all: `speak` then throws
    ///   ``KittenError/audioOutput(_:)``.
    @discardableResult
    public func resume() async -> Bool { await playback.resume() }

    /// Ends the current speech, also a paused one, and silences it at once: ``speak(_:voice:speed:onWord:)`` returns, an
    /// open stream ends without an error, and ``save(_:to:voice:speed:)`` throws `CancellationError`. A call of `onWord`
    /// that is under way or just beginning can still finish.
    public func stop() {
        engine.endCurrent()
    }

    /// Speaks a text of any length, piece by piece. A piece usually lasts up to 20 seconds, and is computed when it is
    /// asked for. Played one right after another, the pieces are the whole speech.
    ///
    /// The speech begins with the first step of the loop, and the loop is also what throws: ``KittenError`` for a voice
    /// or speed that does not exist, ``KittenError/replaced`` when a newer text takes over, ``KittenError/closed``
    /// after ``close()``, ``KittenError/modelDamaged(_:)`` when the damage shows only now, ``KittenError/engine(_:)``
    /// for anything else that goes wrong while it computes, and `CancellationError` when the task is cancelled. A
    /// request with an unknown voice or a wrong speed does not end the current speech.
    ///
    /// - Parameters:
    ///   - text: What to say. Text with nothing to say gives no pieces, or silence.
    ///   - voice: One of ``voices``, in upper or lower case, or nil for the first. Or a mix: `"otis+eleanor"` in equal
    ///     parts, or `"otis:70+eleanor:30"` with a proportion from 0.001 to 1000 for each.
    ///   - speed: 0.7 to 4. 1 is normal. Below 0.7, the voices would not pronounce clearly.
    public func stream(_ text: String, voice: String? = nil, speed: Float = 1) -> SpeechStream {
        SpeechStream(engine: engine, text: text, voice: voice, speed: speed)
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
    ///   ``KittenError/storage(_:)`` when the file cannot be written, or would be larger than the 4 GB of the format,
    ///   which are 24 hours; ``KittenError`` for a voice or speed that does not exist, which does not end the current
    ///   speech; ``KittenError/replaced`` when a newer text takes over; ``KittenError/closed`` after ``close()``;
    ///   ``KittenError/modelDamaged(_:)`` when the damage shows only now; and ``KittenError/engine(_:)`` for anything
    ///   else that goes wrong while it computes.
    @discardableResult
    public func save(
        _ text: String, to url: URL, voice: String? = nil, speed: Float = 1
    ) async throws -> SpeechResult {
        let called = ContinuousClock.now
        let request = try await engine.begin(text: text, voice: voice, speed: speed)
        defer { engine.end(request) }
        let file = try await WAVFile(replacing: url)
        do {
            var (samples, computing) = (0, Duration.zero)
            var firstAudio: Duration?
            while let piece = try await engine.next(request) {
                firstAudio = firstAudio ?? ContinuousClock.now - called
                computing += piece.computing
                samples += piece.samples.count
                try await file.append(piece.samples)
            }
            try await file.complete()
            // `next` returns nil after `stop` too. This is as late as possible: what ends the speech from here on has
            // no effect any more.
            try engine.complete(request)
            try await file.replaceTarget()
            return SpeechResult(audio: .samples(samples), computing: computing, firstAudio: firstAudio ?? .zero)
        } catch {
            await file.discard()
            throw error
        }
    }

    /// Ends the current speech and frees the memory. Returns at once: a piece that is being computed finishes in the
    /// background. Without this, the same happens once neither the engine nor a stream of it is in use.
    public func close() {
        engine.close()
        playback.close()
    }
}

/// What ``KittenTTS/speak(_:voice:speed:onWord:)`` or ``KittenTTS/save(_:to:voice:speed:)`` did.
public struct SpeechResult: Sendable, Equatable {
    /// The length of the speech. After ``KittenTTS/stop()``, of the part that was ready to be played.
    public let audio: Duration
    /// How long it took to compute.
    public let computing: Duration
    /// The time from the call until the first sound was ready to be played, or, when saving, until the first piece was
    /// computed. Zero if there was nothing to say.
    public let firstAudio: Duration
}

/// A running `speak`: its output, its words, and how it ended. The first ending counts, and stops the output.
final class Speech: Sendable {
    let output: any AudioOutput
    private let playback: Playback
    private let ending = OSAllocatedUnfairLock<Engine.Ending?>(initialState: nil)
    private let (words, coming) = AsyncStream.makeStream(of: SpokenWord.self)
    private let allHeard = OSAllocatedUnfairLock(initialState: false)

    init(output: any AudioOutput, playback: Playback) {
        self.output = output
        self.playback = playback
    }

    var hasEnded: Bool { ending.withLock { $0 != nil } }

    func start(onInterruption: @escaping @Sendable (String?) -> Void) throws {
        try output.start(onInterruption: onInterruption)
    }

    // MARK: Words

    /// Words that are about to go to the output.
    func expect(_ words: [SpokenWord]) { words.forEach { coming.yield($0) } }

    /// There are no more words, and all have been heard.
    func expectNoMore() {
        allHeard.withLock { $0 = true }
        coming.finish()
    }

    /// Calls `onWord` for each word when the output reaches it. Returns after the last one, when the speech has ended,
    /// or when its task is cancelled.
    func tell(_ onWord: (@Sendable (SpokenWord) -> Void)?) async {
        guard let onWord else { return }
        var last: Int?
        for await word in words {
            // After the end, the output may be busy with stopping, so it is not asked any more.
            while !hasEnded, !allHeard.withLock({ $0 }) {
                if playback.state == .paused {
                    for await state in playback.states where state != .paused { break }
                    if Task.isCancelled { return }
                    continue
                }
                let heard = await output.heard()
                let left = heard.map { word.start - .samples($0) } ?? .zero
                if left < .zero {
                    if playback.state == .paused { continue }
                    break
                }
                // Usually only once per word. The sound can stop meanwhile, so this looks again, and does not wait for
                // too long in case the speech ends first. Without a clock, or if it stands still, the sound has not
                // begun or waits for something: nobody knows for how long, so this looks about 30 times a second.
                let stands = heard == nil || heard == last
                let pause = min(max(left + .milliseconds(3), .milliseconds(stands ? 34 : 0)), .milliseconds(250))
                last = heard
                do { try await Task.sleep(for: pause, tolerance: .milliseconds(3)) } catch { return }
            }
            if hasEnded || Task.isCancelled { return }
            onWord(word)
        }
    }

    /// Returns the ending that counts.
    @discardableResult
    func end(_ new: Engine.Ending) -> Engine.Ending {
        let (first, ending) = ending.withLock { ending in
            if let ending { return (false, ending) }
            ending = new
            return (true, new)
        }
        if first {
            output.stop()
            playback.end(self)
        }
        return ending
    }
}

/// Pieces of speech, with their words. Made by ``KittenTTS/stream(_:voice:speed:)``. Each loop
/// over it speaks the text anew.
public struct SpeechStream: AsyncSequence, Sendable {
    public typealias Element = SpeechPiece

    let engine: Engine
    let text: String
    let voice: String?
    let speed: Float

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
                request = try await stream.engine.begin(text: stream.text, voice: stream.voice, speed: stream.speed)
            }
            guard let request, let piece = try await stream.engine.next(request) else { return nil }
            over = false
            return SpeechPiece(samples: piece.samples, words: piece.words)
        }
    }
}
