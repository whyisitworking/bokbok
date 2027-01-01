import Foundation

/// The models for ``ChatterboxTTS``.
///
/// Minor versions may add models, so a `switch` needs an `@unknown default`.
#if hasAttribute(nonexhaustive)
@nonexhaustive
#endif
public enum ChatterboxModel: String, CaseIterable, Sendable {
    /// Chatterbox Nano, by Resemble AI, with its own voice. 494 MB.
    case nano
    /// Chatterbox Turbo, by Resemble AI, the larger model, with the same voice as ``nano``. 769 MB. Its language part
    /// does 3.4 times the work, so it is slower. It has not yet been measured on phones.
    case turbo

    /// The voices of the model, in the order of ``ChatterboxTTS/voices``: the first is the default. This needs no
    /// download.
    public var voices: [BokbokVoice] { [BokbokVoice(name: "original", gender: nil, accent: nil)] }

    /// What the names of its files begin with.
    fileprivate var fileName: String { "chatterbox_\(rawValue)" }
}

/// Where the files of a model are.
public struct ChatterboxModelFiles: LocalFiles, Equatable {
    /// The folder and the name of the model, such as `/some/folder/chatterbox_nano`. There is no file of just that
    /// name.
    public let url: URL

    /// The files of the model at `url`, a file URL: for `/some/folder/chatterbox_nano`, these are `chatterbox_nano.ktw`
    /// and `chatterbox_nano.cbv` in `/some/folder`. They must not change while an engine uses them.
    public init(url: URL) {
        self.url = url.absoluteURL // so that equal places are equal, whatever base they were made from
    }

    var names: [String] { ["ktw", "cbv"].map { "\(url.lastPathComponent).\($0)" } }
}

extension ChatterboxModel {
    /// The model that the app contains. Add its files `chatterbox_nano.ktw` and `chatterbox_nano.cbv`, or for ``turbo``
    /// `chatterbox_turbo.ktw` and `chatterbox_turbo.cbv`, to the app target as resources. All else is as for
    /// ``BokbokModel/bundled(in:)``.
    ///
    /// - Throws: ``BokbokError/modelMissing(file:)`` with the name of the first file that is not there.
    public func bundled(in bundle: Bundle = .main) throws -> ChatterboxModelFiles {
        let files = ChatterboxModelFiles(url: (bundle.resourceURL ?? bundle.bundleURL).appendingPathComponent(fileName))
        try files.check()
        return files
    }

    /// Where ``download(from:progress:)`` finds ``nano``: a folder on Hugging Face, at a fixed revision. Hugging Face
    /// sees the IP address of the user. ``turbo`` is at an address of its own, which `download` takes by itself.
    public static let defaultSource = URL(
        string: "https://huggingface.co/gareeeb/bokbok/resolve/\(ReleasedChatterboxFiles.revision)/tts/")!

    /// The size of the model in bytes: 494 MB for ``nano``, 769 MB for ``turbo``. It shares no file with another model.
    public var downloadSize: Int64 { store.downloadSize(self) }

    /// Whether the model has been downloaded completely. As ``BokbokModel/isDownloaded()``.
    public func isDownloaded() -> Bool { store.isDownloaded(self) }

    /// Downloads the model, unless it is already there, and returns where it is. All else is as for
    /// ``BokbokModel/download(from:progress:)``: nothing is ever downloaded without this call, every file is checked
    /// before it is used, and a download that ended early goes on where it stopped.
    ///
    /// - Parameters:
    ///   - source: The folder with the files, by https, or by http if the app allows that. By default, or with `nil`,
    ///     the model's own folder on Hugging Face, at a fixed revision.
    ///   - progress: Is called often, on a background thread.
    /// - Throws: ``BokbokError/download(_:)``, also when there is not enough free space, and `CancellationError`.
    public func download(
        from source: URL? = nil, progress: @escaping @Sendable (DownloadProgress) -> Void = { _ in }
    ) async throws -> ChatterboxModelFiles {
        try await store.download(self, from: source ?? releasedSource, progress: progress)
    }

    /// Deletes what has been downloaded of the model, and what the engine has prepared of voices, also of added ones.
    /// What was prepared is in one folder for both models, so that of the other model goes too: it is only a cache, and
    /// is computed again. The files of added voices are the app's own, and stay.
    ///
    /// A download of this model that is under way ends with `CancellationError`. An engine that has the model open can
    /// go on speaking.
    ///
    /// - Throws: ``BokbokError/storage(_:)`` if a file cannot be deleted.
    public func deleteDownload() async throws {
        try await store.deleteDownload(self)
        do { try deletePrepared(in: ChatterboxNative.preparedVoices) } catch {
            throw BokbokError.storage(error.localizedDescription)
        }
    }

    private var releasedSource: URL {
        switch self {
        case .nano: Self.defaultSource
        case .turbo: URL(string: "https://huggingface.co/gareeeb/bokbok/resolve/\(ReleasedTurboFiles.revision)/tts/")!
        }
    }

    var store: DownloadStore<ChatterboxModel, ChatterboxModelFiles> {
        switch self {
        case .nano: Self.nanoStore
        case .turbo: Self.turboStore
        }
    }

    private static let nanoStore = ChatterboxModel.nano.makeStore(in: ModelStore.folderOfTheApp())
    private static let turboStore = ChatterboxModel.turbo.makeStore(in: ModelStore.folderOfTheApp())

    /// The store of this model in `folder`. Each model has its own, since a store has one revision and deletes the
    /// other folders in it.
    func makeStore(in folder: URL) -> DownloadStore<ChatterboxModel, ChatterboxModelFiles> {
        let (name, revision, files) = switch self {
        case .nano: ("bokbok-chatterbox", ReleasedChatterboxFiles.revision, ReleasedChatterboxFiles.files)
        case .turbo: ("bokbok-chatterbox-turbo", ReleasedTurboFiles.revision, ReleasedTurboFiles.files)
        }
        return DownloadStore(
            root: folder.appendingPathComponent(name, isDirectory: true), revision: revision, files: files
        ) { folder, model in
            ChatterboxModelFiles(url: folder.appendingPathComponent(model.fileName))
        }
    }
}
