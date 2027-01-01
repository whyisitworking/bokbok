/// The sound of a sentence, or a part of it. The places of `words` count from the beginning of their sentence.
nonisolated public struct Part: Equatable, Sendable {
    public var sentence: Int
    public var samples: [Int16]
    public var words: [Word]
    /// The last part of its sentence.
    public var isComplete: Bool
    public init(_ sentence: Int, _ samples: [Int16], _ words: [Word], isComplete: Bool) {
        (self.sentence, self.samples, self.words, self.isComplete) = (sentence, samples, words, isComplete)
    }
}

/// Cuts what an engine makes of the text from sentence `first` to the end into sentences.
nonisolated public struct PieceCutter {
    private let text: String
    private let sentences: [Range<Int>]
    /// Where the text that the engine was given begins.
    private let offset: Int
    /// Samples of the pieces before this one.
    private var taken = 0
    private var current: Int
    private var isDone = false
    /// Where the current sentence begins in the stream.
    private var began = 0

    public init(_ text: String, _ sentences: [Range<Int>], first: Int) {
        (self.text, self.sentences, current) = (text, sentences, first)
        offset = sentences[first].lowerBound
    }

    public mutating func cut(_ piece: Piece) -> [Part] {
        var parts: [Part] = []
        var words: [Word] = []
        var from = 0
        var previous: Word?
        for word in piece.words {
            let source = word.source.moved(by: offset)
            let sentence = max(sentences.sentence(at: source.lowerBound), current)
            if sentence != current {
                let at = previous.map { quietest(piece.samples, middle($0, piece), middle(word, piece)) } ?? 0
                if !isDone || at > from || !words.isEmpty { parts.append(part(piece, from..<at, words, isComplete: true)) }
                parts += (current + 1..<sentence).map(silent)
                words = []
                from = at
                began = taken + at
                current = sentence
                isDone = false
            }
            words.append(Word(source, max(word.start - began, 0), max(word.end - began, 0)))
            previous = word
        }
        if let last = previous {
            // Nothing left to say in the sentence: it is complete without waiting for the next piece.
            // Kitten gives numbers on neighbouring lines one place, which can reach past the sentence.
            let end = sentences[current].upperBound
            let rest = text.part(min(last.source.upperBound + offset, end)..<end)
            isDone = !rest.contains { $0.isLetter || $0.isNumber }
            parts.append(part(piece, from..<piece.samples.count, words, isComplete: isDone))
        } else if !isDone {
            parts.append(part(piece, from..<piece.samples.count, words, isComplete: false))
        }
        taken += piece.samples.count
        return parts
    }

    /// The stream has ended: what is still open is complete, and what never came is silent.
    public mutating func end() -> [Part] {
        let open = isDone ? current + 1 : current
        current = sentences.count - 1
        isDone = true
        return (open..<sentences.count).map(silent)
    }

    private func silent(_ sentence: Int) -> Part { Part(sentence, [], [], isComplete: true) }

    private func part(_ piece: Piece, _ range: Range<Int>, _ words: [Word], isComplete: Bool) -> Part {
        Part(current, toPcm(Array(piece.samples[range])), words, isComplete: isComplete)
    }

    private func middle(_ word: Word, _ piece: Piece) -> Int {
        min(max((word.start + word.end) / 2 - taken, 0), piece.samples.count)
    }

    /// The middle of the quietest 10 ms between two places.
    private func quietest(_ samples: [Float], _ from: Int, _ to: Int) -> Int {
        let window = 240
        var best = (from + to) / 2
        var smallest = Float.greatestFiniteMagnitude
        for start in stride(from: from, through: to - window, by: window / 2) {
            let sum = samples[start..<start + window].reduce(0) { $0 + abs($1) }
            if sum < smallest {
                smallest = sum
                best = start + window / 2
            }
        }
        return best
    }
}

/// Rounds like the library: 1 is 32767, and what is louder is cut.
nonisolated public func toPcm(_ samples: [Float]) -> [Int16] {
    samples.map { $0.isNaN ? 0 : Int16((min(max($0, -1), 1) * 32767).rounded()) }
}
