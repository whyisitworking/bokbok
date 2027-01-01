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
    public init(_ text: String, _ sentences: [Range<Int>], first: Int) { fatalError("Task 1") }
    public mutating func cut(_ piece: Piece) -> [Part] { fatalError("Task 1") }
    /// The stream has ended: what is still open is complete, and what never came is silent.
    public mutating func end() -> [Part] { fatalError("Task 1") }
}

/// Rounds like the library: 1 is 32767, and what is louder is cut.
nonisolated public func toPcm(_ samples: [Float]) -> [Int16] { fatalError("Task 1") }
