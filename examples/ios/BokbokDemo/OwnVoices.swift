import Foundation

/// The voice files that were made here: one for each voice, only on this device and in no backup. Whoever has one can
/// speak with that voice.
enum OwnVoices {
    private static let folder = URL.applicationSupportDirectory
        .appending(path: "own-voices", directoryHint: .isDirectory)

    static func names() -> [String] {
        let files = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        return files.filter { $0.hasSuffix(".cbv") }.compactMap { String($0.dropLast(4)).removingPercentEncoding }
            .sorted { $0.localizedStandardCompare($1) == .orderedAscending }
    }

    /// What was left if the app was killed while it wrote a voice.
    static func deleteUnfinished() {
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        for file in files where file.pathExtension != "cbv" { try? FileManager.default.removeItem(at: file) }
    }

    /// A name can have signs that a file's name cannot.
    static func url(of name: String) -> URL {
        folder.appendingPathComponent(
            (name.addingPercentEncoding(withAllowedCharacters: .alphanumerics) ?? name) + ".cbv")
    }

    static func makeFolder() throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var (folder, values) = (folder, URLResourceValues())
        values.isExcludedFromBackup = true
        try folder.setResourceValues(values)
    }

    static func delete(_ name: String) throws { try FileManager.default.removeItem(at: url(of: name)) }
}
