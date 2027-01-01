import Foundation

nonisolated public enum ReportKind: String, Codable, Sendable, CaseIterable { case wrongSound = "WRONG_SOUND", harmful = "HARMFUL", other = "OTHER" }

nonisolated public struct Report: Sendable {
    public var kind: ReportKind
    public var words: String
    public var text: String?
    public init(_ kind: ReportKind, _ words: String, text: String?) { (self.kind, self.words, self.text) = (kind, words, text) }
}

/// The same as from the Android app, keys sorted.
nonisolated public func reportJSON(_ report: Report, version: String) -> Data { fatalError("Task 4") }

/// False if it could not be sent, or if there is no address.
public func sendReport(_ report: Report, to address: URL?, version: String) async -> Bool { fatalError("Task 4") }
