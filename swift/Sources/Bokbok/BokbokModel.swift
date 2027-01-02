import CBokbok
import Foundation

/// The models there are. All speak English.
///
/// Start with ``nano``. ``mini`` and ``kokoro`` need about eight times the computing of nano,
/// and more memory. On an iPhone 14 Pro with two threads, they were 7 and 9 times faster than real time, and took about
/// 550 MB of an app's memory. Older iPhones have not been measured: try them on the oldest one that you support.
///
/// Minor versions may add models, so a `switch` needs an `@unknown default`.
#if hasAttribute(nonexhaustive)
@nonexhaustive
#endif
public enum BokbokModel: String, CaseIterable, Sendable {
    /// Better sound than pico, and still fast. 95 MB, 10 voices.
    case nano
    /// The smallest and fastest. 55 MB, 4 voices.
    case pico
    /// The largest of the KittenTTS models. 355 MB, 11 voices.
    case mini
    /// Kokoro, another family of voices, such as `af_heart`. 364 MB, 28 voices.
    ///
    /// The first letter of a voice tells its accent, American or British, and the second whether it is female or male.
    /// The British voices, `bf_` and `bm_`, read American pronunciations too: the text is always turned into those.
    case kokoro
}

/// Where the files of a model are.
public struct BokbokModelFiles: LocalFiles, Equatable {
    /// The folder and the name of the model, such as `/some/folder/nano`. There is no file of just that name.
    public let url: URL

    /// The files of the model at `url`, a file URL: for `/some/folder/nano`, these are `nano.ktw`, `nano_en.ktv` and
    /// `en_frontend.ktf` in `/some/folder`. They must not change while an engine uses them.
    public init(url: URL) {
        self.url = url.absoluteURL // so that equal places are equal, whatever base they were made from
    }

    var names: [String] {
        let model = url.lastPathComponent
        return ["\(model).ktw", "\(model)_en.ktv", "en_frontend.ktf"]
    }
}

/// Files that belong together, in one folder.
protocol LocalFiles: Sendable {
    /// The place of the first, or what the names of all begin with.
    var url: URL { get }
    var names: [String] { get }
}

extension LocalFiles {
    /// Throws ``BokbokError/modelMissing(file:)`` for the first file that is not there.
    func check() throws {
        guard url.isFileURL else { throw BokbokError.engine("\(url) is not a file URL") }
        let folder = url.deletingLastPathComponent()
        for name in names where !FileManager.default.fileExists(atPath: folder.appendingPathComponent(name).path) {
            throw BokbokError.modelMissing(file: name)
        }
    }

    /// What a failure of the library means. `kind` is the library's `BB_ERROR_*`: only a damaged file is worth another
    /// download.
    func error(_ message: String, kind: Int32) -> BokbokError {
        let reason = shortened(message, from: names)
        return switch kind {
        case BB_ERROR_DAMAGED_FILE: .modelDamaged(reason)
        case BB_ERROR_ACCELERATOR: .acceleratorFailed(reason)
        default: .engine(reason)
        }
    }
}

/// A message of the library from the file's name on: the whole path would fill the screen of a phone.
func shortened(_ message: String, from names: [String]) -> String {
    let starts = names.lazy.compactMap { message.range(of: "\($0): ", options: .backwards)?.lowerBound }
    return starts.first.map { String(message[$0...]) } ?? message
}

// MARK: Models in the app

extension BokbokModel {
    /// The model that the app contains. Add its three files to the app target as resources: for nano, these are
    /// `nano.ktw`, `nano_en.ktv` and `en_frontend.ktf`. They have to be at the top of the bundle's resources, and are
    /// opened where they are.
    ///
    /// - Throws: ``BokbokError/modelMissing(file:)`` with the name of the first file that is not there.
    public func bundled(in bundle: Bundle = .main) throws -> BokbokModelFiles {
        let files = BokbokModelFiles(url: (bundle.resourceURL ?? bundle.bundleURL).appendingPathComponent(rawValue))
        try files.check()
        return files
    }
}

// MARK: Downloaded models

/// How far a download is, in bytes.
public struct DownloadProgress: Sendable, Equatable {
    /// With what was already on the device.
    public let received: Int64
    /// The size of the whole model.
    public let total: Int64
    /// 0 to 1.
    public var fraction: Double { total > 0 ? Double(received) / Double(total) : 1 }
}

extension BokbokModel {
    /// Where ``download(from:progress:)`` finds the models: a folder on Hugging Face, at a fixed revision. Hugging Face
    /// sees the IP address of the user.
    public static let defaultSource = URL(
        string: "https://huggingface.co/gareeeb/bokbok/resolve/\(ModelStore.standard.revision)/tts/")!

    /// The size of the model in bytes: 95 MB for nano, 55 MB for pico, 355 MB for mini and 364 MB for Kokoro. 25 MB
    /// of each are a file that all of them use, which is downloaded once.
    public var downloadSize: Int64 { ModelStore.standard.downloadSize(self) }

    /// Whether the model has been downloaded completely. Looks at the names and sizes of the files, and does not use
    /// the network.
    ///
    /// It can be false after an update of the app that needs newer files. ``download(from:progress:)`` then downloads
    /// only those that have changed.
    public func isDownloaded() -> Bool { ModelStore.standard.isDownloaded(self) }

    /// Downloads the model, unless it is already there, and returns where it is.
    ///
    /// Nothing is ever downloaded without this call. A model is large, see ``downloadSize``: ask the user first if they
    /// may be on mobile data. The server at `source` sees the user's IP address. Apart from what every request of the
    /// app says, nothing about the app or the user is sent.
    ///
    /// Every file is checked before it is used. The files go to the app's Application Support folder, and are not part
    /// of backups. Mac apps can share that folder, so there they go to one with the app's bundle identifier in it. If
    /// the download fails or its task is cancelled, the next call goes on where it stopped. It does not go on while the
    /// app is suspended.
    ///
    /// On a Mac, do not download in two processes at the same time that share this folder: they would write to the same
    /// files, and both downloads can fail. Within one process there is no such limit.
    ///
    /// Several calls at once share one download. It uses the source of the first, and ends when all of them have been
    /// cancelled. If it fails, it fails for all of them.
    ///
    /// - Parameters:
    ///   - source: The folder with the files, by https, or by http if the app allows that. Name your own server here to
    ///     host them yourself; the files must be those of ``defaultSource``.
    ///   - progress: Is called often, on a background thread. It begins with what is already on the device, and falls
    ///     only if a file has to be started again.
    /// - Throws: ``BokbokError/download(_:)``, also when there is not enough free space, and `CancellationError`.
    public func download(
        from source: URL = defaultSource, progress: @escaping @Sendable (DownloadProgress) -> Void = { _ in }
    ) async throws -> BokbokModelFiles {
        try await ModelStore.standard.download(self, from: source, progress: progress)
    }

    /// Deletes what has been downloaded of the model. The file that all models use stays while another
    /// model is complete or being downloaded, unless it is damaged. It then goes too, and the other models are not
    /// downloaded completely any more: ``download(from:progress:)`` brings back just that file.
    ///
    /// A download of this model that is under way ends with `CancellationError`. An engine that has the model open can
    /// go on speaking. Cancelling the task that calls this does not stop it.
    ///
    /// - Throws: ``BokbokError/storage(_:)`` if a file cannot be deleted. If it is a damaged file that all models use,
    ///   nothing else has been deleted or cancelled then.
    public func deleteDownload() async throws { try await ModelStore.standard.deleteDownload(self) }
}
