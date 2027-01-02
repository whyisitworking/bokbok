import Foundation

nonisolated public enum EngineName: String, CaseIterable, Sendable { case kitten = "Kitten", kokoro = "Kokoro", chatterbox = "Chatterbox" }

/// The raw values are stored with texts and voices, so they never change. They are also the folders of the samples.
nonisolated public enum Model: String, CaseIterable, Codable, Sendable {
    case pico = "PICO", nano = "NANO", mini = "MINI", kokoro = "KOKORO"
    /// Chatterbox Nano, from before there was Turbo.
    case chatterbox = "CHATTERBOX"
    case turbo = "TURBO"

    public var engine: EngineName {
        switch self {
        case .pico, .nano, .mini: .kitten
        case .kokoro: .kokoro
        case .chatterbox, .turbo: .chatterbox
        }
    }
    public var title: String { engine == .kokoro ? size : "\(engine.rawValue) \(size)" }
    /// "Nano", on the tabs for the models of Kitten and Chatterbox.
    public var size: String { self == .chatterbox ? "Nano" : rawValue.prefix(1) + rawValue.dropFirst().lowercased() }
    public var hasSpeed: Bool { engine != .chatterbox }
    public var canMix: Bool { engine != .chatterbox }
}

/// The shelf has each own voice once, with ``Model/chatterbox``. Turbo speaks with the same file, see ``ownVoices(_:shelf:)``.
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
    /// An own voice is the same with Nano and with Turbo.
    public func isSame(as other: Voice) -> Bool { name == other.name && (isOwn || model == other.model) }
    /// Kokoro's names begin with b for the British ones.
    public var isBritish: Bool { model == .kokoro && name.hasPrefix("b") }
    /// In "… is ready", after its download: both models of Chatterbox call their own voice the same.
    public var readyName: String { model.engine == .chatterbox && !isOwn ? model.title : label }
    /// On the voice button.
    public var title: String { "\(label) · \(model.engine.rawValue)" }

    public static let standard = Voice(.pico, "otis", "Otis")
}
