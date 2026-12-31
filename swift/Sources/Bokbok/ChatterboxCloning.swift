import CBokbok
import Foundation

/// The file that makes voices for ``ChatterboxTTS`` from recordings. Speaking does not need it, so it can be deleted
/// once the voice is made.
///
/// **Only clone your own voice, or one whose speaker agreed.** Say so in the app, where people record.
///
/// ```swift
/// let cloning = try await ChatterboxCloning.download()
/// try await cloning.makeVoice(samples: samples, sampleRate: 48_000, name: "me", to: url)
/// try await tts.addVoice(url)
/// try await tts.speak("This is me.", voice: "me")
/// ```
public enum ChatterboxCloning {
    /// Where ``download(from:progress:)`` finds the file: a folder on Hugging Face, at a fixed revision. Hugging Face
    /// sees the IP address of the user.
    public static let defaultSource = URL(
        string: "https://huggingface.co/gareeeb/bokbok/resolve/\(ReleasedCloningFiles.revision)/tts/")!

    /// The size of the file in bytes: 268 MB.
    public static var downloadSize: Int64 { store.downloadSize(.nano) }

    /// Whether the file has been downloaded completely. As ``BokbokModel/isDownloaded()``.
    public static func isDownloaded() -> Bool { store.isDownloaded(.nano) }

    /// Downloads the file, unless it is already there, and returns where it is. All else is as for
    /// ``BokbokModel/download(from:progress:)``.
    ///
    /// - Parameters:
    ///   - source: The folder with the file, by https, or by http if the app allows that.
    ///   - progress: Is called often, on a background thread.
    /// - Throws: ``BokbokError/download(_:)``, also when there is not enough free space, and `CancellationError`.
    public static func download(
        from source: URL = defaultSource, progress: @escaping @Sendable (DownloadProgress) -> Void = { _ in }
    ) async throws -> ChatterboxCloningFiles {
        try await store.download(.nano, from: source, progress: progress)
    }

    /// Deletes what has been downloaded. The voices that were made with it stay. A download that is under way ends with
    /// `CancellationError`.
    ///
    /// - Throws: ``BokbokError/storage(_:)`` if the file cannot be deleted.
    public static func deleteDownload() async throws { try await store.deleteDownload(.nano) }

    static let store = DownloadStore<ChatterboxModel, ChatterboxCloningFiles>(
        root: ModelStore.folderOfTheApp().appendingPathComponent("bokbok-cloning", isDirectory: true),
        revision: ReleasedCloningFiles.revision, files: [.nano: ReleasedCloningFiles.files]
    ) { folder, _ in
        ChatterboxCloningFiles(url: folder.appendingPathComponent(ReleasedCloningFiles.files[0].name))
    }
}

/// Where the file is that makes voices.
public struct ChatterboxCloningFiles: LocalFiles, Equatable {
    /// The file itself, such as `/some/folder/chatterbox_nano_clone.ktw`.
    public let url: URL

    /// The file at `url`, a file URL. It must not change while a voice is being made.
    public init(url: URL) {
        self.url = url.absoluteURL
    }

    var names: [String] { [url.lastPathComponent] }

    /// Makes a voice file from a recording, for ``ChatterboxTTS/addVoice(_:)``. This needs no ``ChatterboxTTS``, and
    /// frees its memory at the end.
    ///
    /// **Only clone your own voice, or one whose speaker agreed.** Whoever has the file can speak with that voice: keep
    /// it where only the app can read it, and out of backups. Nothing leaves the device.
    ///
    /// Several calls run one after another. Cancelling the task has no effect once the work has begun.
    ///
    /// - Parameters:
    ///   - samples: The recording, one channel, in -1 to 1. It has to be longer than 5 seconds, and 10 to 15 are best:
    ///     one person who speaks as the voice is to speak, without music, echo, or silence at the start.
    ///   - sampleRate: Samples per second, 8,000 to 192,000.
    ///   - name: What to call the voice, up to 64 bytes in UTF-8. The names of the model's own voices are taken.
    ///   - url: The file to write, usually with the extension `cbv`, in a folder that exists. It appears only when it
    ///     is complete, and replaces one that was there.
    /// - Throws: ``BokbokError/recording(_:)`` if the recording is of no use, for example too short or silent;
    ///   ``BokbokError/storage(_:)`` if the voice cannot be written, for example because there is not enough free
    ///   space; ``BokbokError/modelMissing(file:)`` or ``BokbokError/modelDamaged(_:)`` for the file at ``url``;
    ///   ``BokbokError/engine(_:)`` for a wrong name, on a device where ``ChatterboxTTS/isSupported`` is false, and for
    ///   anything else; and `CancellationError`.
    public func makeVoice(samples: [Float], sampleRate: Int, name: String, to url: URL) async throws {
        try Task.checkCancellation()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
            Self.queue.async {
                continuation.resume(with: Result {
                    try make(samples: samples, sampleRate: sampleRate, name: name, to: url)
                })
            }
        }
    }

    /// It computes for long, and so must not hold up Swift's shared threads.
    private static let queue = DispatchQueue(label: "Bokbok.cloning", qos: .userInitiated)

    private func make(samples: [Float], sampleRate: Int, name: String, to voice: URL) throws {
        try ChatterboxNative.checkDevice()
        try check()
        guard voice.isFileURL else { throw BokbokError.storage("\(voice) is not a file URL") }
        guard bb_chatterbox_make_voice(
            url.path, samples, Int64(samples.count), Int32(clamping: sampleRate), name, voice.path, 0) != 0
        else { return }
        let (message, kind) = (lastError(), bb_last_error_kind())
        if kind == BB_ERROR_RECORDING { throw BokbokError.recording(message) }
        if kind == BB_ERROR_FILE, message.hasPrefix("\(voice.path): ") {
            throw BokbokError.storage(shortened(message, from: [voice.lastPathComponent]))
        }
        throw error(message, kind: kind)
    }
}
