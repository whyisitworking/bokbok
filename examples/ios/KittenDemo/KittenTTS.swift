import CKittenTTS
import Foundation

struct SpeechError: LocalizedError {
    let errorDescription: String?

    /// The library keeps its last error per thread, so make this right after the call that failed.
    static func last() -> SpeechError {
        SpeechError(errorDescription: String(cString: kt_last_error()))
    }
}

/// How long the library worked on a text. Playing the sound is not counted.
struct SpeechTiming {
    var audio: Double = 0
    var computing: Double = 0
    var firstAudio: Double = 0
}

/// The text-to-speech library with nano loaded. An actor, because a context and a front end serve one thread at a time.
actor KittenTTS {
    static let sampleRate = Double(KT_SAMPLE_RATE)

    /// Silence of the length that KittenTTS leaves between chunks.
    static let pause = [Float](repeating: 0, count: Int(0.15 * sampleRate))

    nonisolated let voices: [String]

    private let model: OpaquePointer
    private let context: OpaquePointer
    private let frontend: OpaquePointer
    private let voicePack: OpaquePointer

    /// iPhones have two fast cores.
    init(threads: Int32 = 2) throws {
        func path(_ name: String) throws -> String {
            guard let url = Bundle.main.url(forResource: name, withExtension: nil) else {
                throw SpeechError(errorDescription: "\(name) is missing from the app")
            }
            return url.path
        }
        guard let model = kt_model_load(try path("nano.ktw")),
              let context = kt_ctx_new(model, threads),
              let frontend = kt_frontend_load(try path("en_frontend.ktf")),
              let voicePack = kt_voices_load(try path("nano_en.ktv"))
        else { throw SpeechError.last() } // the app cannot go on, so nothing is freed
        self.model = model
        self.context = context
        self.frontend = frontend
        self.voicePack = voicePack
        voices = (0..<kt_voices_count(voicePack)).compactMap { kt_voices_name(voicePack, $0).map { String(cString: $0) } }
    }

    deinit {
        kt_ctx_free(context) // before its model
        kt_model_free(model)
        kt_frontend_free(frontend)
        kt_voices_free(voicePack)
    }

    /// Speaks a text. Long texts come in several chunks; each goes to `play` as soon as it is ready. Stops between
    /// chunks if the task is cancelled.
    func speak(_ text: String, voice: String, speed: Float, play: ([Float]) -> Void) throws -> SpeechTiming {
        var timing = SpeechTiming()
        let start = ContinuousClock.now
        let chunks = kt_frontend_run(frontend, text)
        guard chunks >= 0 else { throw SpeechError.last() }

        for chunk in 0..<chunks {
            let samples = try synthesize(chunk: chunk, voice: voice, speed: speed)
            try Task.checkCancellation()
            timing.computing = (ContinuousClock.now - start) / .seconds(1)
            if chunk == 0 { timing.firstAudio = timing.computing }
            timing.audio += Double(samples.count) / Self.sampleRate
            if chunk > 0 {
                timing.audio += Double(Self.pause.count) / Self.sampleRate
                play(Self.pause)
            }
            play(samples)
        }
        return timing
    }

    private func synthesize(chunk: Int32, voice: String, speed: Float) throws -> [Float] {
        var count: Int32 = 0
        var style = [Float](repeating: 0, count: Int(KT_STYLE_DIM))
        guard let tokens = kt_frontend_tokens(frontend, chunk, &count),
              kt_voices_style(voicePack, voice, count, &style) == 0
        else { throw SpeechError.last() }

        let length = kt_synthesize(context, tokens, count, style, speed)
        guard length >= 0 else { throw SpeechError.last() }

        var samples = [Float](repeating: 0, count: Int(length))
        let playable = kt_postprocess(kt_wav(context, nil), length, kt_durations(context, nil), count,
                                      chunk == 0 ? 1 : 0, &samples)
        guard playable >= 0 else { throw SpeechError.last() }
        return Array(samples.prefix(Int(playable)))
    }
}
