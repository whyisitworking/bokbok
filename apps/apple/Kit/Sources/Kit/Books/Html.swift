import Foundation

/// A tolerant reader of the HTML of books: only elements, their attributes, ids and text, in order.
nonisolated final class HtmlElement {
    enum Child { case element(HtmlElement), text(String) }
    let name: String
    let attributes: [String: String]
    var children: [Child] = []

    init(_ name: String, _ attributes: [String: String] = [:]) { (self.name, self.attributes) = (name, attributes) }

    var elements: [HtmlElement] {
        children.compactMap { if case .element(let element) = $0 { element } else { nil } }
    }

    var text: String {
        children.map {
            switch $0 {
            case .text(let text): text
            case .element(let element): element.text
            }
        }.joined()
    }

    /// The first one below with this name that fits.
    func first(_ name: String, where fits: (HtmlElement) -> Bool = { _ in true }) -> HtmlElement? {
        for element in elements {
            if element.name == name && fits(element) { return element }
            if let found = element.first(name, where: fits) { return found }
        }
        return nil
    }
}

nonisolated let htmlBlockTags: Set<String> = [
    "p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "section", "article", "tr", "dt", "dd", "pre",
    "figcaption", "br",
]

nonisolated private let voidTags: Set<String> = [
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
]

/// Deeper elements stay empty, so that a hostile file cannot overflow the stack.
nonisolated private let deepest = 200

/// The root holds everything that was read.
nonisolated func parseHtml(_ source: String) -> HtmlElement {
    let bytes = Array(source.utf8)
    let root = HtmlElement("")
    var open = [root]
    var at = 0

    func find(_ text: String, from: Int) -> Int? {
        let wanted = Array(text.utf8)
        var i = from
        while i <= bytes.count - wanted.count {
            if wanted.indices.allSatisfy({ bytes[i + $0] | (isLetter(bytes[i + $0]) ? 32 : 0) == wanted[$0] }) { return i }
            i += 1
        }
        return nil
    }
    func isLetter(_ byte: UInt8) -> Bool { (65...90).contains(byte) || (97...122).contains(byte) }
    func isSpace(_ byte: UInt8) -> Bool { byte == 32 || (9...13).contains(byte) }
    func string(_ range: Range<Int>) -> String { String(decoding: bytes[range], as: UTF8.self) }
    func add(_ text: String) { open[open.count - 1].children.append(.text(text)) }
    func close(_ name: String) {
        if let i = open.lastIndex(where: { $0.name == name }), i > 0 { open.removeSubrange(i...) }
    }
    func skipSpace() { while at < bytes.count, isSpace(bytes[at]) { at += 1 } }
    func word(until stop: (UInt8) -> Bool) -> String {
        let start = at
        while at < bytes.count, !stop(bytes[at]) { at += 1 }
        return string(start..<at)
    }
    func past(_ mark: String, from: Int) -> Int { find(mark, from: from).map { $0 + mark.utf8.count } ?? bytes.count }

    while at < bytes.count {
        let next = at + 1 < bytes.count ? bytes[at + 1] : 0
        if bytes[at] != UInt8(ascii: "<") || !(isLetter(next) || next == UInt8(ascii: "/") || next == UInt8(ascii: "!") || next == UInt8(ascii: "?")) {
            let start = at
            repeat { at += 1 } while at < bytes.count && bytes[at] != UInt8(ascii: "<")
            add(decodeEntities(string(start..<at)))
        } else if bytes[at...].starts(with: "<!--".utf8) {
            at = past("-->", from: at + 4)
        } else if bytes[at...].starts(with: "<![CDATA[".utf8) {
            let start = at + 9, end = find("]]>", from: start) ?? bytes.count
            add(string(start..<end))
            at = min(end + 3, bytes.count)
        } else if next == UInt8(ascii: "!") || next == UInt8(ascii: "?") {
            at = past(">", from: at)
        } else if next == UInt8(ascii: "/") {
            at += 2
            let name = word { isSpace($0) || $0 == UInt8(ascii: ">") }.lowercased()
            close(name)
            at = past(">", from: at)
        } else {
            at += 1
            let name = word { isSpace($0) || $0 == UInt8(ascii: ">") || $0 == UInt8(ascii: "/") }.lowercased()
            var attributes: [String: String] = [:]
            var closed = false
            while at < bytes.count {
                skipSpace()
                if at >= bytes.count { break }
                if bytes[at] == UInt8(ascii: ">") { at += 1; break }
                if bytes[at] == UInt8(ascii: "/") { at += 1; closed = at < bytes.count && bytes[at] == UInt8(ascii: ">"); continue }
                let key = word { isSpace($0) || $0 == UInt8(ascii: ">") || $0 == UInt8(ascii: "/") || $0 == UInt8(ascii: "=") }
                if key.isEmpty { at += 1; continue }
                skipSpace()
                var value = ""
                if at < bytes.count, bytes[at] == UInt8(ascii: "=") {
                    at += 1
                    skipSpace()
                    if at < bytes.count, bytes[at] == UInt8(ascii: "\"") || bytes[at] == UInt8(ascii: "'") {
                        let quote = bytes[at]
                        at += 1
                        value = word { $0 == quote }
                        at = min(at + 1, bytes.count)
                    } else {
                        value = word { isSpace($0) || $0 == UInt8(ascii: ">") }
                    }
                }
                attributes[key.lowercased()] = decodeEntities(value)
            }
            // What HTML closes by itself.
            if name == "body" { open.removeSubrange(1...) }
            if htmlBlockTags.contains(name), name != "br", open.last?.name == "p" { open.removeLast() }
            if name == "li", open.last?.name == "li" { open.removeLast() }
            let element = HtmlElement(name, attributes)
            open[open.count - 1].children.append(.element(element))
            if name == "script" || name == "style" {
                if !closed { at = past(">", from: find("</\(name)", from: at) ?? bytes.count) }
            } else if !closed, !voidTags.contains(name), open.count < deepest {
                open.append(element)
            }
        }
    }
    return root
}

/// Latin-1 from 160 on, in the order of the numbers.
nonisolated private let latin1 = (
    "nbsp iexcl cent pound curren yen brvbar sect uml copy ordf laquo not shy reg macr deg plusmn sup2 sup3 acute micro "
        + "para middot cedil sup1 ordm raquo frac14 frac12 frac34 iquest Agrave Aacute Acirc Atilde Auml Aring AElig Ccedil "
        + "Egrave Eacute Ecirc Euml Igrave Iacute Icirc Iuml ETH Ntilde Ograve Oacute Ocirc Otilde Ouml times Oslash Ugrave "
        + "Uacute Ucirc Uuml Yacute THORN szlig agrave aacute acirc atilde auml aring aelig ccedil egrave eacute ecirc euml "
        + "igrave iacute icirc iuml eth ntilde ograve oacute ocirc otilde ouml divide oslash ugrave uacute ucirc uuml yacute "
        + "thorn yuml").split(separator: " ")

nonisolated private let entities: [String: Int] = [
    "amp": 38, "lt": 60, "gt": 62, "quot": 34, "apos": 39,
    "OElig": 338, "oelig": 339, "Scaron": 352, "scaron": 353, "Yuml": 376, "fnof": 402, "circ": 710, "tilde": 732,
    "ensp": 8194, "emsp": 8195, "thinsp": 8201, "zwnj": 8204, "zwj": 8205, "ndash": 8211, "mdash": 8212,
    "lsquo": 8216, "rsquo": 8217, "sbquo": 8218, "ldquo": 8220, "rdquo": 8221, "bdquo": 8222, "dagger": 8224,
    "Dagger": 8225, "bull": 8226, "hellip": 8230, "permil": 8240, "prime": 8242, "Prime": 8243, "lsaquo": 8249,
    "rsaquo": 8250, "euro": 8364, "trade": 8482, "minus": 8722,
].merging(latin1.enumerated().map { (String($0.element), 160 + $0.offset) }) { first, _ in first }

/// What is not known stays as it is written.
nonisolated private func decodeEntities(_ text: String) -> String {
    guard text.utf8.contains(UInt8(ascii: "&")) else { return text }
    let pieces = text.split(separator: "&", omittingEmptySubsequences: false)
    var result = String(pieces[0])
    for piece in pieces.dropFirst() {
        // The longest name has eight letters.
        if let end = piece.prefix(12).firstIndex(of: ";"), let scalar = entity(piece[..<end]) {
            result.unicodeScalars.append(scalar)
            result += piece[piece.index(after: end)...]
        } else {
            result += "&" + piece
        }
    }
    return result
}

nonisolated private func entity(_ name: Substring) -> Unicode.Scalar? {
    let number: Int? = if name.hasPrefix("#x") || name.hasPrefix("#X") {
        Int(name.dropFirst(2), radix: 16)
    } else if name.hasPrefix("#") {
        Int(name.dropFirst())
    } else {
        entities[String(name)]
    }
    return number.flatMap { $0 > 0 ? Unicode.Scalar($0) : nil }
}
