import Foundation

nonisolated private let longestName = 80
/// In UTF-8: file systems count bytes, and there is room for the extension.
nonisolated private let longestBytes = 200
nonisolated private let longestSuggestion = 40
/// What one file system or another refuses in a name.
nonisolated private let refused = CharacterSet(charactersIn: "\\/:*?\"<>|")
    .union(CharacterSet(charactersIn: "\u{0}"..."\u{1F}"))
    .union(CharacterSet(charactersIn: "\u{7F}"..."\u{9F}"))

/// A name that every phone and computer takes: at most 80 characters and 200 bytes, without the extension.
nonisolated public func cleanFileName(_ name: String, fallback: String = Words.appName) -> String {
    let allowed = String(String.UnicodeScalarView(name.unicodeScalars.map { refused.contains($0) ? " " : $0 }))
    let oneLine = allowed.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    let ends = CharacterSet(charactersIn: " .")
    var short = String(oneLine.trimmingCharacters(in: ends).prefix(longestName))
    while short.utf8.count > longestBytes { short.removeLast() }
    let clean = short.trimmingCharacters(in: ends)
    return clean.isEmpty ? fallback : clean
}

/// "Welcome back to the channel" for a text that begins so: the first sentence without its mark, at most 40 characters, cut at a word.
nonisolated public func suggestedName(_ text: String) -> String {
    guard let first = splitSentences(text).first else { return "" }
    var name = text.part(first).trimmingCharacters(in: .whitespacesAndNewlines)
    while let last = name.last, ".!?…".contains(last) { name.removeLast() }
    if name.length > longestSuggestion {
        let units = Array(name.utf16.prefix(longestSuggestion + 1))
        var end = units.lastIndex(of: 32) ?? 0
        if end == 0 { end = UTF16.isLeadSurrogate(units[longestSuggestion - 1]) ? longestSuggestion - 1 : longestSuggestion }
        name = name.part(0..<end)
    }
    while let last = name.last, " ,;:".contains(last) { name.removeLast() }
    return name
}
