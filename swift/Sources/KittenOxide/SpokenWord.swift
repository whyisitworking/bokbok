/// A piece of speech, from ``KittenTTS/stream(_:voice:speed:)``.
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
    static func samples(_ count: Int) -> Duration { .seconds(Double(count) / Double(KittenTTS.sampleRate)) }
}

/// A text as C gets it, and where its bytes are in the text of the app.
struct SentText: Sendable {
    /// Without NULs, which C would take for the end.
    let bytes: String
    private let text: String

    /// The start of the latest word. The next one is rarely before it, so there is no need to count from the start.
    private var place: (byte: Int, index: String.Index)
    private var latest: (bytes: Range<Int>, source: Range<String.Index>)?

    init(_ text: String) {
        self.text = text
        // By scalar: a search in the string misses a NUL before a combining accent.
        bytes = String(String.UnicodeScalarView(text.unicodeScalars.filter { $0 != "\0" }))
        place = (0, text.startIndex)
    }

    /// The scalars that have these bytes. NULs around them are left out.
    mutating func source(of range: Range<Int>) -> Range<String.Index> {
        if let latest, latest.bytes == range { return latest.source }
        let scalars = text.unicodeScalars
        if range.lowerBound < place.byte { place = (0, text.startIndex) }
        while place.index < text.endIndex {
            let scalar = scalars[place.index]
            if scalar != "\0" {
                let next = place.byte + scalar.utf8.count
                if next > range.lowerBound { break }
                place.byte = next
            }
            scalars.formIndex(after: &place.index)
        }

        var (byte, index, end) = (place.byte, place.index, place.index)
        while byte < range.upperBound, index < text.endIndex {
            byte += scalars[index] == "\0" ? 0 : scalars[index].utf8.count
            scalars.formIndex(after: &index)
            end = index
        }
        latest = (range, place.index..<end)
        return place.index..<end
    }
}
