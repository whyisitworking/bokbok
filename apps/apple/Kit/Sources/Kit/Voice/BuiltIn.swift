import Bokbok

/// The voices that come with a model, known without its files. The first is the default.
nonisolated public func builtInVoices(_ model: Model) -> [Voice] {
    let names: [String]
    switch model {
    case .pico: names = BokbokModel.pico.voices.map(\.name)
    case .nano: names = BokbokModel.nano.voices.map(\.name)
    case .mini: names = BokbokModel.mini.voices.map(\.name)
    case .kokoro: names = BokbokModel.kokoro.voices.map(\.name)
    case .chatterbox: return [Voice(model, ChatterboxModel.nano.voices[0].name, "Chatterbox")]
    case .turbo: return [Voice(model, ChatterboxModel.turbo.voices[0].name, "Chatterbox")]
    }
    // Otis is first in the Kitten lists; the rest stay as they are.
    return (names.filter { $0 == "otis" } + names.filter { $0 != "otis" }).map { name in
        Voice(model, name, name.split(separator: "_").last!.capitalized)
    }
}

/// The person's own voices, for Nano or Turbo. Empty for the other models.
nonisolated public func ownVoices(_ model: Model, shelf: [Voice]) -> [Voice] {
    guard model.engine == .chatterbox else { return [] }
    return shelf.filter(\.isOwn).map { Voice(model, $0.name, $0.label, file: $0.file) }
}

/// The voice of a stored key. The default one if it has been deleted meanwhile.
nonisolated public func findVoice(_ key: String?, shelf: [Voice]) -> Voice {
    (Model.allCases.flatMap(builtInVoices) + shelf + ownVoices(.turbo, shelf: shelf)).first { $0.key == key } ?? .standard
}

/// "eleanor:70+otis:30" for a share of 30 of the second.
nonisolated public func mixName(_ first: Voice, _ second: Voice, share: Int) -> String {
    "\(first.name):\(100 - share)+\(second.name):\(share)"
}
