import Foundation

nonisolated private let longestText = 20_000_000

public final class AppFileReader: FileReader {
    public init() {}
    /// Goes by what is in the file, and never by its name.
    public func read(_ file: URL, name: String) async -> ReadFile { await Self.readAway(file, name) }

    @concurrent nonisolated private static func readAway(_ file: URL, _ name: String) async -> ReadFile {
        guard let handle = try? FileHandle(forReadingFrom: file) else { return .unreadable }
        defer { try? handle.close() }
        do {
            let head = try handle.read(upToCount: 1024) ?? Data()
            if head.range(of: Data("%PDF".utf8)) != nil { return readPdf(file, name: name) }
            if head.starts(with: Data("PK".utf8)) {
                return readEpub(file, name: (name as NSString).deletingPathExtension)
            }
            if try handle.seekToEnd() > longestText { return .unreadable }
            guard let text = decodeText(try Data(contentsOf: file)) else { return .unreadable }
            return text.allSatisfy(\.isWhitespace) ? .noText : .text(text)
        } catch {
            return .unreadable
        }
    }
}

/// UTF-8, UTF-16 with its mark, or Windows-1252. Nil if it is no text.
nonisolated public func decodeText(_ data: Data) -> String? {
    let text: String?
    if data.starts(with: [0xEF, 0xBB, 0xBF]) {
        text = String(decoding: data.dropFirst(3), as: UTF8.self)
    } else if data.starts(with: [0xFF, 0xFE]) {
        text = String(data: data.dropFirst(2), encoding: .utf16LittleEndian)
    } else if data.starts(with: [0xFE, 0xFF]) {
        text = String(data: data.dropFirst(2), encoding: .utf16BigEndian)
    } else if data.prefix(8000).contains(0) {
        return nil
    } else {
        // Latin-1 takes the few bytes that Windows-1252 has no letter for.
        text = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .windowsCP1252)
            ?? String(data: data, encoding: .isoLatin1)
    }
    return text?.replacing("\r\n", with: "\n").replacing("\r", with: "\n")
}
