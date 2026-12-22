import Foundation

/// The models there are. Both speak English.
public enum KittenModel: String, CaseIterable, Sendable {
    /// The better sound.
    case nano
    /// The smaller and faster one.
    case pico
}

/// Where the files of a model are.
public struct KittenModelFiles: Sendable, Equatable {
    /// The folder and the name of the model, such as `/some/folder/nano`.
    public let path: String

    /// The files of the model at `path`: for `/some/folder/nano`, these are `nano.ktw`, `nano_en.ktv` and
    /// `en_frontend.ktf` in `/some/folder`. They must not change while an engine uses them.
    public init(path: String) {
        self.path = path
    }

    /// Throws ``KittenError/modelMissing(file:)`` for the first file that is not there.
    func check() throws {
        let model = URL(fileURLWithPath: path)
        let folder = model.deletingLastPathComponent()
        for name in ["\(model.lastPathComponent).ktw", "\(model.lastPathComponent)_en.ktv", "en_frontend.ktf"]
        where !FileManager.default.fileExists(atPath: folder.appendingPathComponent(name).path) {
            throw KittenError.modelMissing(file: name)
        }
    }
}
