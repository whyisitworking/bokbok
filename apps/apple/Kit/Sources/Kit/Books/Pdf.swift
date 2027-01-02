import Foundation
import PDFKit

nonisolated private let pagesPerChapter = 20
nonisolated private let ends = ".!?:”\""

/// Chapters from the outline, else of 20 pages each.
nonisolated public func readPdf(_ file: URL, name: String) -> ReadFile {
    guard let document = PDFDocument(url: file) else { return .unreadable }
    if document.isLocked { return .locked }
    let count = document.pageCount
    let raw: [[String]] = (0..<count).map { number in
        autoreleasepool {
            (document.page(at: number)?.string ?? "").split(whereSeparator: \.isNewline).map(String.init)
        }
    }
    guard raw.contains(where: { $0.contains { $0.contains(where: \.isLetter) } }) else { return .noText }
    let pages = joinPages(raw)

    let own = document.documentAttributes?[PDFDocumentAttribute.titleAttribute] as? String ?? ""
    let title = own.contains(where: \.isLetter) ? own : (name as NSString).deletingPathExtension

    var chapters: [BookChapter] = []
    func chapter(_ heading: String, _ from: Int, _ to: Int) {
        var body = joinSheets(pages[from..<to])
        let first = body.range(of: "\n\n")
        if body[..<(first?.lowerBound ?? body.endIndex)].caseInsensitiveCompare(heading) == .orderedSame {
            body = first.map { String(body[$0.upperBound...]) } ?? ""
        }
        if hasWords(body) { chapters.append(BookChapter(title: heading, text: "\(heading)\n\n\(body)")) }
    }

    let entries = outline(document)
    if !entries.isEmpty {
        // As for EPUB: what stands before the contents begin is kept only when there is much of it.
        let first = entries[0].page
        if joinSheets(pages[..<first]).utf16.count > 500 { chapter(title, 0, first) }
        for (i, entry) in entries.enumerated() {
            let heading = entry.title.isEmpty ? String(chapters.count + 1) : entry.title
            chapter(heading, entry.page, i + 1 < entries.count ? entries[i + 1].page : count)
        }
    } else if count > pagesPerChapter {
        for from in stride(from: 0, to: count, by: pagesPerChapter) {
            let to = min(from + pagesPerChapter, count)
            let body = joinSheets(pages[from..<to])
            if hasWords(body) { chapters.append(BookChapter(title: Words.pages(from + 1, to: to), text: body)) }
        }
    } else {
        let text = joinSheets(pages[...])
        return hasWords(text) ? .text(text) : .noText
    }
    return chapters.isEmpty ? .noText : .book(title: title, chapters: chapters)
}

/// Where each entry of the contents begins. Fewer than two are no contents.
nonisolated private func outline(_ document: PDFDocument) -> [(title: String, page: Int)] {
    func children(_ item: PDFOutline) -> [PDFOutline] { (0..<item.numberOfChildren).compactMap { item.child(at: $0) } }
    var level = document.outlineRoot.map(children) ?? []
    // A book with one part around everything has its chapters inside.
    if level.count == 1 && level[0].numberOfChildren > 0 { level = children(level[0]) }
    var found: [(title: String, page: Int, order: Int)] = []
    for (order, item) in level.enumerated() {
        guard let page = (item.destination ?? (item.action as? PDFActionGoTo)?.destination)?.page else { continue }
        let index = document.index(for: page)
        if index == NSNotFound { continue }
        found.append(((item.label ?? "").trimmingCharacters(in: .whitespacesAndNewlines), index, order))
    }
    // Of two on one page, the first gets the text.
    var entries: [(title: String, page: Int)] = []
    for entry in found.sorted(by: { ($0.page, $0.order) < ($1.page, $1.order) }) where entry.page != entries.last?.page {
        entries.append((entry.title, entry.page))
    }
    return entries.count >= 2 ? entries : []
}

nonisolated private func isNumber(_ line: String) -> Bool {
    line.allSatisfy(\.isWholeNumber)
        || (line == line.lowercased() || line == line.uppercased())
        && line.uppercased().range(
            of: "^M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$", options: .regularExpression) != nil
}

nonisolated private func edges(_ lines: [String]) -> [Int] {
    lines.indices.filter { $0 < 2 || $0 >= lines.count - 2 }
}

/// The same for lines that differ only in their numbers.
nonisolated private func key(_ line: String) -> String { String(line.map { $0.isWholeNumber ? "#" : $0 }) }

nonisolated private func isHyphenated(_ line: Substring, _ next: String) -> Bool {
    line.hasSuffix("-") && line.dropLast().last?.isLetter == true && next.first?.isLowercase == true
}

/// The lines of each page become the text of each page: without headers, footers and page numbers, and with broken lines joined.
nonisolated public func joinPages(_ pages: [[String]]) -> [String] {
    let trimmed = pages.map { page in
        page.map { $0.split(whereSeparator: \.isWhitespace).joined(separator: " ") }.filter { !$0.isEmpty }
    }
    // How many pages have this line at their top or bottom, whatever its number is.
    var seen: [String: Int] = [:]
    for lines in trimmed {
        for line in Set(edges(lines).map { key(lines[$0]) }) { seen[line, default: 0] += 1 }
    }
    func isRepeated(_ line: String) -> Bool {
        let count = seen[key(line)] ?? 0
        return count >= 3 && count * 5 >= trimmed.count * 2
    }
    return trimmed.map { lines in
        if lines.count < 2 { return lines.joined() }
        let drop = Set(edges(lines).filter { isNumber(lines[$0]) || isRepeated(lines[$0]) })
        return join(lines.indices.filter { !drop.contains($0) }.map { lines[$0] })
    }
}

nonisolated private func join(_ lines: [String]) -> String {
    if lines.isEmpty { return "" }
    let lengths = lines.map(\.count).sorted()
    let median = Double(lengths[(lengths.count - 1) / 2] + lengths[lengths.count / 2]) / 2
    var text = ""
    for (i, line) in lines.enumerated() {
        if i + 1 == lines.count {
            text += line
        } else if isHyphenated(line[...], lines[i + 1]) {
            text += line.dropLast()
        } else if let last = line.last, ends.contains(last), Double(line.count) < 0.7 * median {
            text += line + "\n\n"
        } else {
            text += line + " "
        }
    }
    return text
}

/// Puts clean pages one after the other, so that a sentence which goes over a page is not cut.
nonisolated private func joinSheets(_ pages: ArraySlice<String>) -> String {
    var text = ""
    for page in pages where !page.isEmpty {
        if let last = text.last {
            if isHyphenated(text.suffix(2), page) {
                text.removeLast()
            } else {
                text += ends.contains(last) ? "\n\n" : " "
            }
        }
        text += page
    }
    return text
}
