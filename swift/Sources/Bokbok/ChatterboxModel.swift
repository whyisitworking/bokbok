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
    /// The model that the app contains. Add its files `chatterbox_nano.ktw` and `chatterbox_nano.cbv` to the app target
    /// as resources. All else is as for ``BokbokModel/bundled(in:)``.
    ///
    /// - Throws: ``BokbokError/modelMissing(file:)`` with the name of the first file that is not there.
    public func bundled(in bundle: Bundle = .main) throws -> ChatterboxModelFiles {
        let files = ChatterboxModelFiles(url: (bundle.resourceURL ?? bundle.bundleURL).appendingPathComponent(fileName))
        try files.check()
        return files
    }

    /// Where ``download(from:progress:)`` finds the model: a folder on Hugging Face, at a fixed revision. Hugging Face
    /// sees the IP address of the user.
    public static let defaultSource = URL(
        string: "https://huggingface.co/gareeeb/bokbok/resolve/\(ReleasedChatterboxFiles.revision)/tts/")!

    /// The size of the model in bytes: 494 MB. It shares no file with a ``BokbokModel``.
    public var downloadSize: Int64 { Self.store.downloadSize(self) }

    /// Whether the model has been downloaded completely. As ``BokbokModel/isDownloaded()``.
    public func isDownloaded() -> Bool { Self.store.isDownloaded(self) }

    /// Downloads the model, unless it is already there, and returns where it is. All else is as for
    /// ``BokbokModel/download(from:progress:)``: nothing is ever downloaded without this call, every file is checked
    /// before it is used, and a download that ended early goes on where it stopped.
    ///
    /// - Parameters:
    ///   - source: The folder with the files, by https, or by http if the app allows that.
    ///   - progress: Is called often, on a background thread.
    /// - Throws: ``BokbokError/download(_:)``, also when there is not enough free space, and `CancellationError`.
    public func download(
        from source: URL = defaultSource, progress: @escaping @Sendable (DownloadProgress) -> Void = { _ in }
    ) async throws -> ChatterboxModelFiles {
        try await Self.store.download(self, from: source, progress: progress)
    }

    /// Deletes what has been downloaded of the model, and what the engine has prepared of its voices, also of added
    /// ones. The files of added voices are the app's own, and stay.
    ///
    /// A download of this model that is under way ends with `CancellationError`. An engine that has the model open can
    /// go on speaking.
    ///
    /// - Throws: ``BokbokError/storage(_:)`` if a file cannot be deleted.
    public func deleteDownload() async throws {
        try await Self.store.deleteDownload(self)
        do { try FileManager.default.removeItem(at: ChatterboxNative.preparedVoices) } catch CocoaError.fileNoSuchFile {
        } catch { throw BokbokError.storage(error.localizedDescription) }
    }

    static let store = DownloadStore<ChatterboxModel, ChatterboxModelFiles>(
        root: ModelStore.folderOfTheApp().appendingPathComponent("bokbok-chatterbox", isDirectory: true),
        revision: ReleasedChatterboxFiles.revision, files: ReleasedChatterboxFiles.files
    ) { folder, model in
        ChatterboxModelFiles(url: folder.appendingPathComponent(model.fileName))
    }
}
