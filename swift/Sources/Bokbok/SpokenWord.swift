/// A piece of speech, from `stream` of ``BokbokTTS`` or ``ChatterboxTTS``.
public struct SpeechPiece: Sendable, Equatable {
    /// 24 kHz mono, in -1 to 1.
    public let samples: [Float]
    /// The words that are heard in it, in order. A word that is too long for one piece is in each that has part of it.
    public let words: [SpokenWord]
}

/// A word, its place in the text, and when it is heard.
///
/// The times come from the lengths that the model plans for its sounds, not from the sound. After pauses, words began
/// within about 0.05 seconds of them in most measurements. Between words that run together, there is no such check.
public struct SpokenWord: Sendable, Equatable {
    /// The word as it is spoken, with its punctuation: “$5” is spoken as “five” and “dollars”.
    /// Kokoro reports it as one word, “$5”.
    public let text: String
    /// What it stands for in the text that you gave, so `text[word.source]` is the word as it was written. Signs
    /// without a sound after it can be part of that, such as the dash and the emoji in “café — 🙂”.
    ///
    /// Words that were written as one have the same place, like the two of “$5”. So do all words of a longer stretch
    /// that is spelled out, like “3 + 4 = 7”.
    public let source: Range<String.Index>
    /// When it begins, since the start of the whole speech.
    public let start: Duration
    /// When it ends, since the start of the whole speech.
    public let end: Duration
}

extension Duration {
    /// How long so many samples last.
    static func samples(_ count: Int) -> Duration { .seconds(Double(count) / Double(BokbokTTS.sampleRate)) }
}
