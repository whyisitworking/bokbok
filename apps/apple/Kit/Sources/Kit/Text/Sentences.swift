import Foundation

// Places in a text count UTF-16 units, as text views and the store do. A place in one `String` says nothing about another.

nonisolated extension String {
    /// In UTF-16 units.
    public var length: Int { utf16.count }

    /// The part at these places. Places that are out of range are brought back into it.
    public func part(_ range: Range<Int>) -> String {
        let text = self as NSString
        let from = min(max(range.lowerBound, 0), text.length)
        return text.substring(with: NSRange(location: from, length: max(min(range.upperBound, text.length) - from, 0)))
    }
}

nonisolated private let longest = 400
nonisolated private let marks = Set(".!?…".utf16)
nonisolated private let closers = Set("\"'”’)]»".utf16)
nonisolated private let commas = Set(",;:".utf16)
nonisolated private let shortened: Set<String> = [
    "mr", "mrs", "ms", "dr", "prof", "st", "vs", "etc", "e.g", "i.e", "no", "jr", "sr",
]

/// Where the sentences are. They cover the text without gaps; the space after a sentence belongs to it. Empty if there is
/// only space. None is longer than 401.
nonisolated public func splitSentences(_ text: String) -> [Range<Int>] {
    let units = Array(text.utf16)
    var sentences: [Range<Int>] = []
    // Space before the first word does not end a sentence, nor count towards its length.
    guard var from = units.firstIndex(where: { !isSpace($0) }) else { return [] }
    var start = 0
    var i = from
    while i < units.count {
        var end = 0
        if units[i] == 10 || units[i] == 13 {
            end = i + 1
        } else if marks.contains(units[i]) {
            var after = i + 1
            while after < units.count, after - from <= longest, marks.contains(units[after]) || closers.contains(units[after]) {
                after += 1
            }
            if after - from <= longest {
                if endsSentence(units, mark: i, after: after) { end = after } else { i = after - 1 }
            }
        }
        if end == 0, i - from + 1 >= longest { end = cut(units, from: from, last: i) }
        if end == 0 {
            i += 1
            continue
        }
        while end < units.count, isSpace(units[end]) { end += 1 }
        sentences.append(start..<end)
        (start, from, i) = (end, end, end)
    }
    if start < units.count { sentences.append(start..<units.count) }
    return sentences
}

/// Whether the marks from `mark` to `after` end a sentence.
nonisolated private func endsSentence(_ units: [UInt16], mark: Int, after: Int) -> Bool {
    if after < units.count, !isSpace(units[after]) { return false }
    var next = after
    while next < units.count, isSpace(units[next]) { next += 1 }
    if next < units.count, let first = Unicode.Scalar(units[next]), first.properties.isLowercase { return false }
    if units[mark] != 46 || after != mark + 1 { return true }
    var first = mark
    while first > 0, mark - first < 5, isLetter(units[first - 1]) || units[first - 1] == 46 { first -= 1 }
    let word = String(decoding: units[first..<mark], as: UTF16.self)
    let isInitial = word.count == 1 && word.first!.isUppercase
    return !isInitial && !shortened.contains(word.lowercased())
}

/// Where to cut a sentence that is too long: after a comma or the like, else at a space, else after `last`.
nonisolated private func cut(_ units: [UInt16], from: Int, last: Int) -> Int {
    var space = 0
    for i in stride(from: last, through: from + longest / 2, by: -1) where isSpace(units[i]) {
        if commas.contains(units[i - 1]) { return i + 1 }
        if space == 0 { space = i + 1 }
    }
    if space != 0 { return space }
    let isHalf = UTF16.isLeadSurrogate(units[last]) && last + 1 < units.count && UTF16.isTrailSurrogate(units[last + 1])
    return isHalf ? last : last + 1
}

nonisolated private func isSpace(_ unit: UInt16) -> Bool { Unicode.Scalar(unit)?.properties.isWhitespace ?? false }
nonisolated private func isLetter(_ unit: UInt16) -> Bool { Unicode.Scalar(unit)?.properties.isAlphabetic ?? false }

nonisolated extension [Range<Int>] {
    /// The one that has this place. The last one for a place behind the end, 0 if there is none.
    public func sentence(at place: Int) -> Int {
        var (low, high) = (0, count)
        while low < high {
            let middle = (low + high) / 2
            if self[middle].lowerBound <= place { low = middle + 1 } else { high = middle }
        }
        return Swift.max(low - 1, 0)
    }
}

nonisolated public let charactersPerSecond = 15.0

/// At least 1 for any text.
nonisolated public func estimatedSeconds(_ characters: Int, speed: Double = 1) -> Int {
    max(Int((Double(characters) / (charactersPerSecond * speed)).rounded()), 1)
}
