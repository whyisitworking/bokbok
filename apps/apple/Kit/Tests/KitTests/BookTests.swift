#if os(macOS)
import Foundation
import Testing
@testable import Kit

/// Packed by the system's own `zip`.
private func epub(_ files: [(String, String)]) throws -> URL {
    let folder = temporaryFolder(), result = temporaryFolder().appending(path: "book.epub")
    for (name, text) in files {
        let file = folder.appending(path: name)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: file)
    }
    let zip = Process()
    zip.executableURL = URL(filePath: "/usr/bin/zip")
    zip.arguments = ["-q", "-r", "-X", result.path, "."]
    zip.currentDirectoryURL = folder
    try zip.run()
    zip.waitUntilExit()
    return result
}

struct EpubTests {
    private let container = ("META-INF/container.xml", """
        <container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
        <rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>
        """)
    private func opf(_ items: String, _ spine: String) -> (String, String) {
        ("OEBPS/book.opf", """
            <package xmlns="http://www.idpf.org/2007/opf" xmlns:dc="http://purl.org/dc/elements/1.1/">
            <metadata><dc:title>Alice in Wonderland</dc:title></metadata>
            <manifest>\(items)</manifest><spine toc="ncx">\(spine)</spine></package>
            """)
    }
    private let nav = ("OEBPS/nav.xhtml", """
        <html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc"><ol>
        <li><a href="text%201.xhtml#c1">Down the Rabbit-Hole</a></li><li><a href="text%201.xhtml#c2">The Pool of Tears</a></li>
        <li><a href="two.xhtml">A Caucus-Race</a></li></ol></nav></body></html>
        """)
    private let navItem = #"<item id="n" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/>"#
    private let items = #"<item id="a" href="text%201.xhtml" media-type="application/xhtml+xml"/>"#
        + #"<item id="b" href="two.xhtml" media-type="application/xhtml+xml"/>"#
    private let spine = #"<itemref idref="n"/><itemref idref="a"/><itemref idref="b"/>"#
    private let one = ("OEBPS/text 1.xhtml", """
        <html><body><h2 id="c1">Down the Rabbit-Hole</h2>
        <p>Alice was <i>very</i> tired.<span class="pagenum">7</span>&nbsp;&mdash; So.</p><img alt="A rabbit" src="r.png"/><p>So she
        slept.</p><h2 id="c2">The Pool of Tears</h2><p>Curiouser!</p></body></html>
        """)
    private let two = ("OEBPS/two.xhtml", "<html><body><p>They ran.</p></body></html>")

    private func chapters(_ files: [(String, String)]) throws -> (title: String, chapters: [BookChapter]) {
        guard case .book(let title, let chapters) = readEpub(try epub(files)) else { Issue.record("not a book"); return ("", []) }
        return (title, chapters)
    }

    @Test func `chapters come from the book's own table of contents`() throws {
        let book = try chapters([container, opf(navItem + items, spine), nav, one, two])
        #expect(book.title == "Alice in Wonderland")
        #expect(book.chapters.map(\.title) == ["Down the Rabbit-Hole", "The Pool of Tears", "A Caucus-Race"])
        // The title once, then the text without page numbers and pictures.
        #expect(book.chapters.first?.text == "Down the Rabbit-Hole\n\nAlice was very tired. — So.\n\nSo she slept.")
        #expect(book.chapters.last?.text == "A Caucus-Race\n\nThey ran.")
    }
    @Test func `an older book has its contents in another file`() throws {
        let ncx = ("OEBPS/toc.ncx", """
            <ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap><navPoint><navLabel><text>One</text>
            </navLabel><content src="two.xhtml"/></navPoint></navMap></ncx>
            """)
        let old = #"<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/><item id="b" href="two.xhtml" media-type="application/xhtml+xml"/>"#
        #expect(try chapters([container, opf(old, #"<itemref idref="b"/>"#), ncx, two]).chapters.map(\.title) == ["One"])
    }
    @Test func `without contents every file is a chapter`() throws {
        let book = try chapters([container, opf(items, #"<itemref idref="a"/><itemref idref="b"/>"#), one, two])
        #expect(book.chapters.map(\.title) == ["Down the Rabbit-Hole", "2"])
    }
    @Test func `broken and protected books say so`() throws {
        let locked = ("META-INF/encryption.xml", """
            <encryption xmlns:enc="http://www.w3.org/2001/04/xmlenc#"><enc:EncryptedData>
            <enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/></enc:EncryptedData></encryption>
            """)
        #expect(readEpub(try epub([container, opf(navItem + items, spine), nav, one, two, locked])) == .locked)
        #expect(readEpub(try epub([("something", "else")])) == .unreadable)
        let junk = temporaryFolder().appending(path: "junk")
        try Data("PK and then nothing".utf8).write(to: junk)
        #expect(readEpub(junk) == .unreadable)
        #expect(try chapters([container, opf(navItem + items, spine), nav, one]).chapters.count == 2)  // a chapter is missing
    }
    @Test func `goes by the content, not by the name`() async throws {
        let reader = AppFileReader()
        guard case .book = await reader.read(try epub([container, opf(navItem + items, spine), nav, one, two]), name: "x.txt")
        else { Issue.record(); return }
        let text = temporaryFolder().appending(path: "t")
        try Data("Hello.".utf8).write(to: text)
        #expect(await reader.read(text, name: "x.pdf") == .text("Hello."))
        try Data([1, 0, 0, 7, 0]).write(to: text)
        #expect(await reader.read(text, name: "x.txt") == .unreadable)
        try Data().write(to: text)
        #expect(await reader.read(text, name: "x.txt") == .noText)
    }
}

struct PageLinesTests {
    @Test func `headers and page numbers go, broken lines come together`() {
        let pages = ["apple", "bread", "candy", "dough", "honey"].enumerated().map { i, thing in
            ["ALICE IN WONDERLAND", "The \(thing) was consid-", "ered by her, as well as", "she could, to be \(thing).", "\(i + 1)"]
        }
        #expect(joinPages(pages)[2] == "The candy was considered by her, as well as she could, to be candy.")
    }
    @Test func `a short last line ends a paragraph`() {
        let page = ["This is the first long line of a paragraph and", "it ends here.", "This is the next paragraph, which is long too,", "and goes on."]
        #expect(joinPages([page])[0].components(separatedBy: "\n\n").count == 2)
    }
    @Test func `a line that is repeated only on two pages stays`() {
        #expect(joinPages([["Yes.", "Some words here that differ 0."], ["Yes.", "Some words here that differ 1."]])[0].contains("Yes."))
    }
}

struct PlainTextTests {
    @Test func `reads the usual encodings`() {
        #expect(decodeText(Data("Café".utf8)) == "Café")
        #expect(decodeText("Café".data(using: .windowsCP1252)!) == "Café")
        #expect(decodeText(Data([0xEF, 0xBB, 0xBF]) + Data("Café".utf8)) == "Café")
        #expect(decodeText(Data([0xFF, 0xFE]) + "Café".data(using: .utf16LittleEndian)!) == "Café")
        #expect(decodeText(Data([1, 0, 0, 7, 0])) == nil)
    }
}
#endif
