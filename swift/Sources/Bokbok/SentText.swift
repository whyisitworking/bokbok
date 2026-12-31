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
