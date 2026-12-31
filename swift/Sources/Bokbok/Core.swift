import Foundation

/// What `BokbokTTS` and `ChatterboxTTS` do in the same way. They say what each function promises.
final class Core: Sendable {
    let engine: Engine
    let playback = Playback()
    private let interruptions: InterruptionBehavior
    private let makeOutput: @Sendable () -> any AudioOutput

    init(engine: Engine, interruptions: InterruptionBehavior, makeOutput: @escaping @Sendable () -> any AudioOutput) {
        self.engine = engine
        self.interruptions = interruptions
        self.makeOutput = makeOutput
    }

    func speak(
        _ text: String, voice: String?, _ manner: Manner, onWord: (@Sendable (SpokenWord) -> Void)?
    ) async throws -> SpeechResult {
        var tally = Tally()
        let speech = Speech(output: makeOutput(), playback: playback)
        defer { playback.end(speech) } // also if it did not begin
        return try await withTaskCancellationHandler {
            let request: Engine.Request
            do {
                request = try await engine.begin(text: text, voice: voice, manner) { [playback] in
                    playback.begin(speech)
                } onEnd: { speech.end($0) }
            } catch {
                speech.end(.failure(error)) // an early `resume` may have taken the audio session
                throw error
            }
            defer { engine.end(request) }
            // Ends with this scope, whatever ends that.
            async let telling: Void = speech.tell(onWord)
            do {
                while let piece = try await engine.next(request), !speech.hasEnded {
                    if tally.firstAudio == nil {
                        do {
                            try speech.start { [weak speech, engine, playback, interruptions] failure in
                                guard let speech else { return }
                                if failure == nil, interruptions == .pause { return playback.pause(speech) }
                                speech.end(.failure(failure.map(BokbokError.audioOutput) ?? .interrupted))
                                engine.end(request)
                            }
                        } catch is AudioSession.Refused where interruptions == .pause {
                            playback.pause(speech)
                        } catch {
                            throw BokbokError.audioOutput(error.localizedDescription)
                        }
                    }
                    tally.add(piece)
                    speech.expect(piece.words)
                    await speech.output.enqueue(piece.samples)
                }
                if tally.firstAudio != nil { await speech.output.finish() }
                speech.expectNoMore()
                if !speech.hasEnded { await telling }
            } catch {
                speech.end(.failure(error))
            }
            // Without effect if something has ended it before.
            try speech.end(.success(())).get()
            return tally.result
        } onCancel: {
            speech.end(.failure(CancellationError()))
        }
    }

    func save(_ text: String, to url: URL, voice: String?, _ manner: Manner) async throws -> SpeechResult {
        var tally = Tally()
        let request = try await engine.begin(text: text, voice: voice, manner)
        defer { engine.end(request) }
        let file = try await WAVFile(replacing: url)
        do {
            while let piece = try await engine.next(request) {
                tally.add(piece)
                try await file.append(piece.samples)
            }
            try await file.complete()
            // `next` returns nil after `stop` too. This is as late as possible: what ends the speech from here on has
            // no effect any more.
            try engine.complete(request)
            try await file.replaceTarget()
            return tally.result
        } catch {
            await file.discard()
            throw error
        }
    }

    func close() {
        engine.close()
        playback.close()
    }
}

/// Adds up the pieces of a speech. Begins with the call of the app.
private struct Tally {
    private let called = ContinuousClock.now
    private var samples = 0
    private var computing = Duration.zero
    /// Nil until there is a piece.
    private(set) var firstAudio: Duration?

    /// Once the piece can be played or saved.
    mutating func add(_ piece: Piece) {
        firstAudio = firstAudio ?? ContinuousClock.now - called
        computing += piece.computing
        samples += piece.samples.count
    }

    var result: SpeechResult {
        SpeechResult(audio: .samples(samples), computing: computing, firstAudio: firstAudio ?? .zero)
    }
}
