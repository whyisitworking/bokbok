import Foundation

/// These only hide the fonts: the text can be read.
nonisolated private let fontOnly: Set<String> = ["http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC"]
nonisolated private let headingTags: Set<String> = ["h1", "h2", "h3", "h4", "h5", "h6"]
nonisolated private let skippedTags: Set<String> = ["script", "style", "nav", "svg", "img", "head"]
nonisolated private let skippedTypes: Set<String> = ["toc", "landmarks", "pagebreak"]

nonisolated private struct Block { let text: String, heading: Bool }
/// The blocks of one file, and for every id the block where it stands.
nonisolated private struct Page { var path: String, blocks: [Block] = [], ids: [String: Int] = [:] }
nonisolated private struct Entry { let title: String, href: String?, inside: [Entry] }
nonisolated private struct Listed { let path: String, type: String, properties: [String] }

nonisolated public func readEpub(_ file: URL) -> ReadFile {
    readEpub(file, name: file.deletingPathExtension().lastPathComponent)
}

/// `name` is the title of a book that does not say its own.
nonisolated func readEpub(_ file: URL, name: String) -> ReadFile {
    guard let zip = try? ZipArchive(file) else { return .unreadable }
    let locked = xml(zip, "META-INF/encryption.xml")?.all("EncryptionMethod")
        .contains { !fontOnly.contains($0.attributes["Algorithm"] ?? "") }
    if locked == true { return .locked }

    guard let packagePath = xml(zip, "META-INF/container.xml")?.all("rootfile").first?.attributes["full-path"],
          let package = xml(zip, packagePath) else { return .unreadable }
    let ownTitle = clean(package.all("metadata").first?.all("title").first?.text ?? "")
    let title = ownTitle.isEmpty ? name : ownTitle

    var items: [String: Listed] = [:]
    for item in package.all("item") {
        items[item.attributes["id"] ?? ""] = Listed(
            path: resolve(packagePath, item.attributes["href"] ?? "").path,
            type: item.attributes["media-type"] ?? "",
            properties: (item.attributes["properties"] ?? "").split(whereSeparator: \.isWhitespace).map(String.init)
        )
    }
    let nav = items.values.first { $0.properties.contains("nav") }
    let ncx = items.values.first { $0.type == "application/x-dtbncx+xml" }
    let pages: [Page] = package.all("itemref")
        .filter { $0.attributes["linear"] != "no" }
        .compactMap { items[$0.attributes["idref"] ?? ""] }
        .filter { $0.path != nav?.path && $0.path != ncx?.path }
        .compactMap { item in html(zip, item.path).map { page(item.path, $0) } }

    // All blocks of the book in one row, so that a chapter can go over several files.
    let blocks = pages.flatMap(\.blocks)
    var starts = [0]
    for page in pages { starts.append(starts[starts.count - 1] + page.blocks.count) }

    func places(_ entries: [Entry], _ contents: String) -> [(title: String, at: Int)] {
        // A book with one part around everything has its chapters inside.
        var level = entries
        while level.count == 1 && !level[0].inside.isEmpty { level = level[0].inside }
        let found: [(title: String, at: Int)] = level.compactMap { entry in
            guard let href = entry.href else { return nil }
            let (path, id) = resolve(contents, href)
            guard let i = pages.firstIndex(where: { $0.path == path }) else { return nil }
            return (entry.title, starts[i] + (pages[i].ids[id] ?? 0))
        }
        return found.enumerated().sorted { ($0.element.at, $0.offset) < ($1.element.at, $1.offset) }.map(\.element)
    }
    var entries: [(title: String, at: Int)] = []
    if let nav, let document = html(zip, nav.path) { entries = places(navEntries(document), nav.path) }
    if entries.isEmpty, let ncx, let document = xml(zip, ncx.path) { entries = places(ncxEntries(document), ncx.path) }

    var parts: [(title: String, blocks: ArraySlice<Block>)] = []
    if entries.isEmpty {
        for page in pages { parts.append((page.blocks.first(where: \.heading)?.text ?? "", page.blocks[...])) }
    } else {
        let before = blocks[..<entries[0].at]
        if before.reduce(0, { $0 + $1.text.utf16.count }) > 500 { parts.append((title, before)) }
        for (i, entry) in entries.enumerated() {
            let end = i + 1 < entries.count ? entries[i + 1].at : blocks.count
            parts.append((entry.title, blocks[entry.at..<end]))
        }
    }

    var chapters: [BookChapter] = []
    for (own, part) in parts {
        let repeated = part.first?.text.caseInsensitiveCompare(own) == .orderedSame
        let body = repeated ? part.dropFirst() : part
        if !body.contains(where: { hasWords($0.text) }) { continue }
        let heading = own.isEmpty ? String(chapters.count + 1) : own
        chapters.append(BookChapter(title: heading, text: ([heading] + body.map(\.text)).joined(separator: "\n\n")))
    }
    return chapters.isEmpty ? .noText : .book(title: title, chapters: chapters)
}

nonisolated func hasWords(_ text: String) -> Bool { text.contains { $0.isLetter || $0.isNumber } }

nonisolated private func clean(_ text: String) -> String {
    text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
}

nonisolated private func page(_ path: String, _ document: HtmlElement) -> Page {
    var page = Page(path: path)
    var text = ""
    var heading = false
    func end() {
        let block = clean(text)
        if !block.isEmpty { page.blocks.append(Block(text: block, heading: heading)) }
        text = ""
        heading = false
    }
    func visit(_ element: HtmlElement, skipped: Bool) {
        let block = !skipped && htmlBlockTags.contains(element.name)
        if block { end() }
        // An entry of the contents may point at something that is left out.
        if let id = element.attributes["id"], page.ids[id] == nil { page.ids[id] = page.blocks.count }
        let skip = skipped || isSkipped(element)
        if block && headingTags.contains(element.name) { heading = true }
        for child in element.children {
            switch child {
            case .element(let inside): visit(inside, skipped: skip)
            case .text(let piece): if !skip { text += piece }
            }
        }
        if !skip && htmlBlockTags.contains(element.name) { end() }
    }
    visit(document, skipped: false)
    end()
    return page
}

nonisolated private func types(_ element: HtmlElement) -> [String] {
    (element.attributes["epub:type"] ?? "").split(whereSeparator: \.isWhitespace).map(String.init)
}

nonisolated private func isSkipped(_ element: HtmlElement) -> Bool {
    skippedTags.contains(element.name) || types(element).contains(where: skippedTypes.contains)
        || element.attributes["class"]?.contains("pagenum") == true
}

nonisolated private func navEntries(_ document: HtmlElement) -> [Entry] {
    func list(_ parent: HtmlElement) -> [Entry] {
        parent.elements.filter { $0.name == "li" }.map { item in
            let link = item.elements.first { $0.name == "a" && $0.attributes["href"] != nil }
            let inside = item.elements.first { $0.name == "ol" }
            return Entry(title: clean(link?.text ?? ""), href: link?.attributes["href"], inside: inside.map { list($0) } ?? [])
        }
    }
    let nav = document.first("nav") { types($0).contains("toc") }
    guard let top = nav?.first("ol") else { return [] }
    return list(top)
}

nonisolated private func ncxEntries(_ document: XmlElement) -> [Entry] {
    func points(_ parent: XmlElement) -> [Entry] {
        parent.children.filter { $0.name == "navPoint" }.map { point in
            let label = point.children.first { $0.name == "navLabel" }?.text ?? ""
            let source = point.children.first { $0.name == "content" }?.attributes["src"]
            return Entry(title: clean(label), href: source, inside: points(point))
        }
    }
    return document.all("navMap").first.map { points($0) } ?? []
}

nonisolated private func html(_ zip: ZipArchive, _ path: String) -> HtmlElement? {
    zip.data(path).flatMap(decodeText).map(parseHtml)
}

/// An element of one of the book's XML files, under its name without the prefix.
nonisolated private final class XmlElement {
    let name: String
    let attributes: [String: String]
    var children: [XmlElement] = []
    /// Its own text and that of everything inside it.
    var text = ""
    init(_ name: String, _ attributes: [String: String]) { (self.name, self.attributes) = (name, attributes) }

    func all(_ name: String) -> [XmlElement] {
        (self.name == name ? [self] : []) + children.flatMap { $0.all(name) }
    }
}

nonisolated private final class XmlTree: NSObject, XMLParserDelegate {
    let root = XmlElement("", [:])
    private var open: [XmlElement] = []

    func parser(_ parser: XMLParser, didStartElement elementName: String, namespaceURI: String?,
                qualifiedName qName: String?, attributes attributeDict: [String: String]) {
        // No book is this deep, and reading it later must not overflow the stack.
        if open.count > 200 { return parser.abortParsing() }
        let element = XmlElement(String(elementName.split(separator: ":").last ?? ""), attributeDict)
        (open.last ?? root).children.append(element)
        open.append(element)
    }

    func parser(_ parser: XMLParser, didEndElement elementName: String, namespaceURI: String?, qualifiedName qName: String?) {
        guard let element = open.popLast() else { return }
        open.last?.text += element.text
    }

    func parser(_ parser: XMLParser, foundCharacters string: String) { open.last?.text += string }
}

/// A damaged file gives what could be read of it.
nonisolated private func xml(_ zip: ZipArchive, _ path: String) -> XmlElement? {
    guard let data = zip.data(path) else { return nil }
    let parser = XMLParser(data: data)
    let tree = XmlTree()
    parser.delegate = tree
    parser.shouldResolveExternalEntities = false
    parser.parse()
    return tree.root
}

/// The path in the ZIP and the id that `href` names, seen from the file `from`.
nonisolated private func resolve(_ from: String, _ href: String) -> (path: String, id: String) {
    func decode(_ text: Substring) -> String { text.removingPercentEncoding ?? String(text) }
    let halves = href.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false)
    let file = halves.first.map(decode) ?? ""
    var parts = from.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
    if !file.isEmpty {
        parts.removeLast()
        for part in file.split(separator: "/") {
            switch part {
            case ".": break
            case "..": _ = parts.popLast()
            default: parts.append(String(part))
            }
        }
    }
    return (parts.joined(separator: "/"), halves.count > 1 ? decode(halves[1]) : "")
}
