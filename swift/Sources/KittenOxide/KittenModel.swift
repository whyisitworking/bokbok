import CKittenOxide
import Foundation

/// The models there are. Both speak English.
///
/// Minor versions may add models, so a `switch` needs an `@unknown default`.
#if hasAttribute(nonexhaustive)
@nonexhaustive
#endif
public enum KittenModel: String, CaseIterable, Sendable {
    /// The better sound.
    case nano
    /// The smaller and faster one.
    case pico
}

/// Where the files of a model are.
public struct KittenModelFiles: Sendable, Equatable {
    /// The folder and the name of the model, such as `/some/folder/nano`. There is no file of just that name.
    public let url: URL

    /// The files of the model at `url`, a file URL: for `/some/folder/nano`, these are `nano.ktw`, `nano_en.ktv` and
    /// `en_frontend.ktf` in `/some/folder`. They must not change while an engine uses them.
    public init(url: URL) {
        self.url = url.absoluteURL // so that equal places are equal, whatever base they were made from
    }

    private var names: [String] {
        let model = url.lastPathComponent
        return ["\(model).ktw", "\(model)_en.ktv", "en_frontend.ktf"]
    }

    /// Throws ``KittenError/modelMissing(file:)`` for the first file that is not there.
    func check() throws {
        guard url.isFileURL else { throw KittenError.engine("\(url) is not a file URL") }
        let folder = url.deletingLastPathComponent()
        for name in names where !FileManager.default.fileExists(atPath: folder.appendingPathComponent(name).path) {
            throw KittenError.modelMissing(file: name)
        }
    }

    /// What a failed opening means. `kind` is the library's `KT_ERROR_*`: only a damaged file is worth another
    /// download.
    func openingError(_ message: String, kind: Int32) -> KittenError {
        // From the file's name on: the whole path would fill the screen of a phone.
        let starts = names.lazy.compactMap { message.range(of: "\($0): ", options: .backwards)?.lowerBound }
        let reason = starts.first.map { String(message[$0...]) } ?? message
        return kind == KT_ERROR_DAMAGED_FILE ? .modelDamaged(reason) : .engine(reason)
    }
}

// MARK: Models in the app

extension KittenModel {
    /// The model that the app contains. Add its three files to the app target as resources: for nano, these are
    /// `nano.ktw`, `nano_en.ktv` and `en_frontend.ktf`. They have to be at the top of the bundle's resources, and are
    /// opened where they are.
    ///
    /// - Throws: ``KittenError/modelMissing(file:)`` with the name of the first file that is not there.
    public func bundled(in bundle: Bundle = .main) throws -> KittenModelFiles {
        let files = KittenModelFiles(url: (bundle.resourceURL ?? bundle.bundleURL).appendingPathComponent(rawValue))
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

extension KittenModel {
    /// Where ``download(from:progress:)`` finds the models: a folder on Hugging Face, at a fixed revision. Hugging Face
    /// sees the IP address of the user.
    public static let defaultSource = URL(
        string: "https://huggingface.co/gareeeb/kitten-oxide/resolve/\(ModelStore.standard.revision)/tts/")!

    /// The size of the model in bytes: 95 MB for nano, 55 MB for pico. 25 MB of each are a file that both use, which is
    /// downloaded once.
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
    /// Several calls at once share one download. It uses the source of the first, and ends when all of them have been
    /// cancelled. If it fails, it fails for all of them.
    ///
    /// - Parameters:
    ///   - source: The folder with the files, by https, or by http if the app allows that. Name your own server here to
    ///     host them yourself; the files must be those of ``defaultSource``.
    ///   - progress: Is called often, on a background thread. It begins with what is already on the device, and falls
    ///     only if a file has to be started again.
    /// - Throws: ``KittenError/download(_:)``, also when there is not enough free space, and `CancellationError`.
    public func download(
        from source: URL = defaultSource, progress: @escaping @Sendable (DownloadProgress) -> Void = { _ in }
    ) async throws -> KittenModelFiles {
        try await ModelStore.standard.download(self, from: source, progress: progress)
    }

    /// Deletes what has been downloaded of the model. The file that both models use stays if the other model is
    /// complete or being downloaded.
    ///
    /// A download of this model that is under way ends with `CancellationError`. An engine that has the model open can
    /// go on speaking. Cancelling the task that calls this does not stop it.
    ///
    /// - Throws: ``KittenError/storage(_:)`` if a file cannot be deleted.
    public func deleteDownload() async throws { try await ModelStore.standard.deleteDownload(self) }
}

extension ModelStore {
    /// On the Mac, all apps without a sandbox have the same Application Support folder. Without one each, they would
    /// delete each other's models.
    static func folderOfTheApp(
        identifier: String? = Bundle.main.bundleIdentifier, process: String = ProcessInfo.processInfo.processName
    ) -> URL {
        #if os(macOS)
        .applicationSupportDirectory.appendingPathComponent(identifier ?? process, isDirectory: true)
        #else
        .applicationSupportDirectory
        #endif
    }

    /// The files of this release.
    static let standard: ModelStore = {
        let frontend = ModelFile(
            name: "en_frontend.ktf", size: 24_652_160,
            sha256: "6531494be33b3129aa4268a2ec0fe75adca10223af69df591a4562f9157ab3b6")
        return ModelStore(
            root: folderOfTheApp().appendingPathComponent("kitten-oxide", isDirectory: true),
            revision: "9672350e9a2836e80733143200a02042ee682576",
            files: [
                .nano: [
                    ModelFile(
                        name: "nano.ktw", size: 65_449_024,
                        sha256: "1b083d435efea26963fac5d47268d0884ccb86041087e5280be663696a21c62d"),
                    ModelFile(
                        name: "nano_en.ktv", size: 5_222_896,
                        sha256: "6a6b697cc80cd8d36c0134b37e32e065cb5cf2749d2df35834a1d07704e5706d"),
                    frontend,
                ],
                .pico: [
                    ModelFile(
                        name: "pico.ktw", size: 28_379_328,
                        sha256: "587a8f5f975e2e5ea2a5e734d626735a95a903304a3fd513187817e01ea9c006"),
                    ModelFile(
                        name: "pico_en.ktv", size: 2_089_168,
                        sha256: "22fef11eda324a9ad05ffb8213c035613f8e8f03081e627f7909728a840eaeed"),
                    frontend,
                ],
            ])
    }()
}
