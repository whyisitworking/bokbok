/// A voice of a model, and what its authors say about it.
public struct BokbokVoice: Sendable, Hashable {
    /// Minor versions may add cases, so a `switch` needs an `@unknown default`.
    #if hasAttribute(nonexhaustive)
    @nonexhaustive
    #endif
    public enum Gender: Sendable {
        case female
        case male
    }

    /// Minor versions may add cases, so a `switch` needs an `@unknown default`.
    #if hasAttribute(nonexhaustive)
    @nonexhaustive
    #endif
    public enum Accent: Sendable {
        case american
        case british
    }

    /// The name to speak with, such as `eleanor` or `af_heart`.
    public let name: String
    /// Nil if the authors do not say.
    public let gender: Gender?
    /// The accent of the speaker, or nil if the authors do not say: KittenML does not for any voice of nano, pico and
    /// mini. The text is always turned into American pronunciations, also for a British voice.
    public let accent: Accent?
}

extension BokbokModel {
    /// The voices of the model, in the order of ``BokbokTTS/voices``: the first is the default. This needs no download.
    public var voices: [BokbokVoice] {
        // The genders are those of the tables of English voices in KittenML's model cards, which name no accents:
        // https://huggingface.co/KittenML/kitten-tts-2-nano, and the same with -pico and -mini.
        // Kokoro's genders and accents are those of https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md.
        switch self {
        case .nano:
            Self.voices(.female, ["eleanor", "martha", "serena", "iris", "grace", "edith"])
                + Self.voices(.male, ["otis", "vincent", "max", "danny"])
        case .pico:
            Self.voices(.female, ["eleanor", "edith"]) + Self.voices(.male, ["otis", "frank"])
        case .mini:
            Self.voices(.female, ["eleanor", "martha", "serena", "iris", "grace", "edith", "diana"])
                + Self.voices(.male, ["otis", "vincent", "max", "danny"])
        case .kokoro:
            Self.voices(.female, [
                "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole", "af_nova",
                "af_river", "af_sarah", "af_sky",
            ], .american) + Self.voices(.male, [
                "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa",
            ], .american) + Self.voices(.female, ["bf_alice", "bf_emma", "bf_isabella", "bf_lily"], .british)
                + Self.voices(.male, ["bm_daniel", "bm_fable", "bm_george", "bm_lewis"], .british)
        }
    }

    private static func voices(
        _ gender: BokbokVoice.Gender, _ names: [String], _ accent: BokbokVoice.Accent? = nil
    ) -> [BokbokVoice] {
        names.map { BokbokVoice(name: $0, gender: gender, accent: accent) }
    }
}
