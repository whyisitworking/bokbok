private let enoughToMeasure = 5.0

/// How long each sentence lasts, in seconds: as made where it is made, else from the number of its characters. Before a
/// place that was moved to, a guess stays as it was, so that a better rate does not change the time up to there.
struct Lengths {
    private let sentences: [Range<Int>]
    /// Characters a second until enough is made to measure it.
    private let firstRate: Double
    /// The guesses that stay.
    private var held: [Double?]
    private var samples: [Int]
    private var complete: [Bool]
    private var completeSamples = 0
    private var completeCharacters = 0
    /// `starts[i]` is where sentence i begins; the last one is the end.
    private var starts: [Double]
    private var isStale = true

    init(_ sentences: [Range<Int>], rate: Double) {
        (self.sentences, firstRate) = (sentences, rate)
        held = Array(repeating: nil, count: sentences.count)
        samples = Array(repeating: 0, count: sentences.count)
        complete = Array(repeating: false, count: sentences.count)
        starts = Array(repeating: 0, count: sentences.count + 1)
    }

    /// Seconds of the complete sentences.
    var made: Double { Double(completeSamples) / Double(sampleRate) }

    /// Characters a second.
    var rate: Double { made >= enoughToMeasure ? Double(completeCharacters) / made : firstRate }

    /// The guesses before this sentence stay as they are now.
    mutating func hold(before sentence: Int) {
        sum()
        for i in 0..<sentence where !complete[i] && held[i] == nil { held[i] = starts[i + 1] - starts[i] }
    }

    /// Takes over what another voice or speed took up to this sentence, `factor` times as long.
    mutating func carry(_ other: inout Lengths, before sentence: Int, times factor: Double) {
        for i in 0..<sentence { held[i] = (other.before(i + 1) - other.before(i)) * factor }
        isStale = true
    }

    mutating func total() -> Double {
        sum()
        return starts[sentences.count]
    }

    mutating func before(_ sentence: Int) -> Double {
        sum()
        return starts[sentence]
    }

    mutating func set(_ sentence: Int, size: Int, isComplete: Bool) {
        if samples[sentence] == size && complete[sentence] == isComplete { return }
        if complete[sentence] { count(sentence, -1) }
        (samples[sentence], complete[sentence]) = (size, isComplete)
        if isComplete { count(sentence, 1) }
        isStale = true
    }

    /// The sentence at this time, and the seconds into it. There has to be at least one sentence.
    mutating func at(_ seconds: Double) -> (sentence: Int, into: Double) {
        sum()
        var (low, high) = (0, sentences.count - 1)
        // The last one that begins at or before the time, so that silent sentences are passed over.
        while low < high {
            let middle = (low + high + 1) / 2
            if starts[middle] <= seconds { low = middle } else { high = middle - 1 }
        }
        return (low, min(max(seconds - starts[low], 0), starts[low + 1] - starts[low]))
    }

    private mutating func count(_ sentence: Int, _ sign: Int) {
        completeSamples += sign * samples[sentence]
        completeCharacters += sign * sentences[sentence].count
    }

    private mutating func sum() {
        if !isStale { return }
        let rate = rate
        for i in sentences.indices {
            let there = Double(samples[i]) / Double(sampleRate)
            starts[i + 1] = starts[i] + (complete[i] ? there : max(held[i] ?? Double(sentences[i].count) / rate, there))
        }
        isStale = false
    }
}
