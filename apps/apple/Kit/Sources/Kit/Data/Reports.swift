import Foundation

nonisolated public enum ReportKind: String, Codable, Sendable, CaseIterable { case wrongSound = "WRONG_SOUND", harmful = "HARMFUL", other = "OTHER" }

nonisolated public struct Report: Sendable {
    public var kind: ReportKind
    public var words: String
    public var text: String?
    public init(_ kind: ReportKind, _ words: String, text: String?) { (self.kind, self.words, self.text) = (kind, words, text) }
}

/// A document of Google's Firestore, as from the Android app, keys sorted. Its rules refuse anything longer.
nonisolated public func reportJSON(_ report: Report, version: String) -> Data {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    var fields = [
        "kind": ["stringValue": report.kind.rawValue], "version": ["stringValue": version],
        "words": ["stringValue": String(report.words.unicodeScalars.prefix(5_000))],
    ]
    if let text = report.text { fields["text"] = ["stringValue": String(text.unicodeScalars.prefix(20_000))] }
    // Strings only: this cannot fail.
    return try! encoder.encode(["fields": fields])
}

/// False if it could not be sent, or if there is no address.
public func sendReport(_ report: Report, to address: URL?, version: String) async -> Bool {
    guard let address else { return false }
    var request = URLRequest(url: address, timeoutInterval: 10)
    request.httpMethod = "POST"
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    // The system's own value names the device's system.
    request.setValue("Bokbok", forHTTPHeaderField: "User-Agent")
    request.httpBody = reportJSON(report, version: version)
    let session = URLSession(configuration: .ephemeral, delegate: NoRedirects(), delegateQueue: nil)
    defer { session.finishTasksAndInvalidate() }
    guard let (_, answer) = try? await session.data(for: request), let http = answer as? HTTPURLResponse else { return false }
    return (200...299).contains(http.statusCode)
}


// A followed redirect loses the body and would still answer 200.
nonisolated private final class NoRedirects: NSObject, URLSessionTaskDelegate {
    func urlSession(
        _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest
    ) async -> URLRequest? { nil }
}
