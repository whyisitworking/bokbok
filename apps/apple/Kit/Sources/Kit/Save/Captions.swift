import Foundation

nonisolated private let line = 42

nonisolated private struct Shown {
    /// The places in the text.
    var source: Range<Int>
    var text: String
    /// In samples from the beginning of the file, as `end`.
    var start: Int
    var end: Int
    var isLastOfSentence: Bool
}

/// An SRT file: at most two lines of 42 characters at a time. Empty if nothing is spoken.
nonisolated public func captions(_ text: String, _ sound: any MadeSound) -> String {
    let groups = grouped(shownWords(text, sound))
    return groups.enumerated().map { i, group in
        let start = group[group.startIndex].start
        let next = i + 1 < groups.count ? groups[i + 1].first!.start : .max
        // At least a second on the screen, if the next one leaves room for it.
        let end = max(group.last!.end, min(start + sampleRate, next))
        return "\(i + 1)\n\(time(start)) --> \(time(end))\n\(lines(group.map(\.text)))\n"
    }.joined(separator: "\n")
}

/// All words, with their times in the whole file.
nonisolated private func shownWords(_ text: String, _ sound: any MadeSound) -> [Shown] {
    var all: [Shown] = []
    var before = 0
    for sentence in 0..<sound.sentences {
        let words = sound.words(sentence)
        for (i, word) in words.enumerated() {
            var source = word.source
            var start = before + word.start
            // Words with nothing between them in the text are written as one, so no space is put into them.
            var isJoined = false
            if let last = all.last, source.lowerBound <= last.source.upperBound {
                let end = max(last.source.upperBound, source.upperBound)
                if source == last.source || end - last.source.lowerBound <= line {
                    source = last.source.lowerBound..<end
                    start = last.start
                    isJoined = true
                }
            }
            let shown = Shown(
                source: source, text: cut(text.part(source).trimmingCharacters(in: .whitespacesAndNewlines)),
                start: start, end: before + word.end, isLastOfSentence: i == words.count - 1
            )
            if isJoined { all[all.count - 1] = shown } else { all.append(shown) }
        }
        before += sound.size(sentence)
    }
    return all
}

/// A word that is longer than a line loses its end.
nonisolated private func cut(_ word: String) -> String {
    if word.length <= line { return word }
    let isHalf = UTF16.isLeadSurrogate((word as NSString).character(at: line - 1))
    return word.part(0..<(isHalf ? line - 1 : line))
}

/// The words of one caption after another.
nonisolated private func grouped(_ words: [Shown]) -> [ArraySlice<Shown>] {
    var groups: [ArraySlice<Shown>] = []
    var from = 0
    while from < words.count {
        var to = from + 1
        while to < words.count, !endsSentence(words[to - 1]), fits(words[from...to].map(\.text)) { to += 1 }
        if to < words.count, !endsSentence(words[to - 1]) {
            // Rather break after a comma, if that leaves enough to read.
            let comma = stride(from: to, through: from + 1, by: -1).first { words[$0 - 1].text.last.map(",;:".contains) ?? false }
            if let comma, words[from..<comma].map(\.text).joined(separator: " ").length >= line / 2 { to = comma }
        }
        groups.append(words[from..<to])
        from = to
    }
    return groups
}

nonisolated private func endsSentence(_ word: Shown) -> Bool {
    guard word.isLastOfSentence, let mark = word.text.last(where: { !"\"'”’»)]}".contains($0) }) else { return false }
    return ".!?…".contains(mark)
}

nonisolated private func fits(_ words: [String]) -> Bool {
    lines(words).split(separator: "\n").allSatisfy { $0.utf16.count <= line }
}

/// One line, or two whose lengths differ as little as possible.
nonisolated private func lines(_ words: [String]) -> String {
    let whole = words.joined(separator: " ")
    if whole.length <= line { return whole }
    let pairs = (1..<max(words.count, 1)).map {
        (words[..<$0].joined(separator: " "), words[$0...].joined(separator: " "))
    }.filter { $0.0.length <= line && $0.1.length <= line }
    guard let best = pairs.min(by: { abs($0.0.length - $0.1.length) < abs($1.0.length - $1.1.length) }) else { return whole }
    return "\(best.0)\n\(best.1)"
}

nonisolated private func time(_ samples: Int) -> String {
    let ms = samples * 1000 / sampleRate
    return String(format: "%02d:%02d:%02d,%03d", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}
