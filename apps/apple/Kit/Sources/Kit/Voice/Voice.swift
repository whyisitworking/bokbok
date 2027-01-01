import Foundation

nonisolated public enum EngineName: String, CaseIterable, Sendable { case kitten = "Kitten", kokoro = "Kokoro", chatterbox = "Chatterbox" }

/// The raw values are stored with texts and voices, so they never change. They are also the folders of the samples.
nonisolated public enum Model: String, CaseIterable, Codable, Sendable {
    case pico = "PICO", nano = "NANO", mini = "MINI", kokoro = "KOKORO", chatterbox = "CHATTERBOX"

    public var engine: EngineName {
        switch self {
        case .pico, .nano, .mini: .kitten
        case .kokoro: .kokoro
        case .chatterbox: .chatterbox
        }
    }
    public var title: String { engine == .kitten ? "Kitten \(size)" : size }
    /// "Nano", on the tabs for Kitten's sizes.
    public var size: String { rawValue.prefix(1) + rawValue.dropFirst().lowercased() }
    public var hasSpeed: Bool { self != .chatterbox }
    public var canMix: Bool { self != .chatterbox }
}

nonisolated public struct Voice: Hashable, Codable, Sendable {
    public var model: Model
    /// What the library calls it: "otis", a mix such as "otis:70+eleanor:30", or "own-1767225600000".
    public var name: String
    /// What the person calls it.
    public var label: String
    /// The file of the person's own voice, in the folder of the ``VoiceShelf``. Nil for all others.
    public var file: String?

    public init(_ model: Model, _ name: String, _ label: String, file: String? = nil) {
        (self.model, self.name, self.label, self.file) = (model, name, label, file)
    }

    /// For storing.
    public var key: String { "\(model.rawValue)/\(name)" }
    public var isOwn: Bool { file != nil }
    public var isMix: Bool { name.contains("+") }
    /// Kokoro's names begin with b for the British ones.
    public var isBritish: Bool { model == .kokoro && name.hasPrefix("b") }
    /// On the voice button.
    public var title: String { "\(label) · \(model.engine.rawValue)" }

    public static let standard = Voice(.pico, "otis", "Otis")
}
