import CBokbok
import Foundation

/// The C API of `bokbok_chatterbox.h`.
struct ChatterboxNative: SpeechModel, @unchecked Sendable {
    private let tts: OpaquePointer
    private let files: ChatterboxModelFiles

    /// Where the engine keeps what it computes of voices. Not in the folder of the downloads, which deletes what it
    /// does not know.
    static let preparedVoices =
        ModelStore.folderOfTheApp().appendingPathComponent("bokbok-chatterbox-voices", isDirectory: true)

    /// For `Engine.open`. Keeps what it computes of voices in `prepared`, a folder that has nothing else.
    init(
        _ files: ChatterboxModelFiles, threads: Int, method: ChatterboxMethod?, watermark: Bool, cpuFallback: Bool,
        prepared: URL
    ) throws {
        try Self.checkDevice()
        try files.check()
        guard let tts = bb_chatterbox_open(files.url.path, nativeThreads(threads)) else {
            throw files.error(lastError(), kind: bb_last_error_kind())
        }
        // `Engine.open` sets the accelerator after these, as it has to be, and then prepares the voice.
        // Without the folder, nothing is kept: the first speech then takes longer, and that is all.
        let isReady = (try? makePrepared(prepared)) != nil
        guard bb_chatterbox_set_cache_folder(tts, isReady ? prepared.path : nil) == 0,
            bb_chatterbox_set_method(tts, method?.native ?? BB_CHATTERBOX_AUTO) == 0,
            bb_chatterbox_set_watermark(tts, watermark ? 1 : 0) == 0,
            bb_chatterbox_set_cpu_fallback(tts, cpuFallback ? 1 : 0) == 0
        else {
            defer { bb_chatterbox_free(tts) }
            throw files.error(lastError(), kind: bb_last_error_kind())
        }
        (self.tts, self.files) = (tts, files)
    }

    static func checkDevice() throws {
        guard ChatterboxTTS.isSupported else {
            throw BokbokError.engine("Chatterbox needs an iPhone or iPad with an A13 or a later chip.")
        }
    }

    func voices() -> [String] { voiceNames(bb_chatterbox_voice_count(tts)) { bb_chatterbox_voice_name(tts, $0) } }

    func checked(_ voice: String, among voices: [String]) throws -> String {
        try checkedPlainVoice(voice, among: voices)
    }

    func start(_ text: String, voice: String?, _ manner: Manner) throws {
        let sampling = manner.sampling
        var native = bb_chatterbox_sampling(
            temperature: sampling.temperature, top_p: sampling.topP, top_k: Int32(clamping: sampling.topK),
            repetition_penalty: sampling.repetitionPenalty)
        guard bb_chatterbox_set_sampling(tts, &native) == 0, bb_chatterbox_set_seed(tts, manner.seed) == 0,
            bb_chatterbox_start(tts, text, voice) == 0
        else {
            // Removed since it was checked.
            if let voice, bb_last_error_kind() == BB_ERROR_UNKNOWN_VOICE { throw BokbokError.unknownVoice(voice) }
            throw files.error(lastError(), kind: bb_last_error_kind())
        }
    }

    func next(_ text: inout SentText) throws -> (samples: [Float], words: [SpokenWord])? {
        try nextPiece(of: files, in: &text) {
            bb_chatterbox_next(tts, &$0, &$1)
        } words: {
            bb_chatterbox_words(tts, &$0)
        }
    }

    func use(_ accelerator: Accelerator) throws -> (inUse: Accelerator, problem: String?) {
        let inUse = bb_chatterbox_set_accelerator(tts, accelerator.native)
        guard inUse >= 0 else { throw files.error(lastError(), kind: bb_last_error_kind()) }
        // Not `lastError`: the call worked.
        return (acceleratorInUse(), bb_chatterbox_accelerator_problem(tts).map { String(cString: $0) })
    }

    /// Not with every `use`: preparing the first voice would end a text that another one speaks.
    func prepare() throws {
        guard bb_chatterbox_prepare(tts, nil) == 0 else { throw files.error(lastError(), kind: bb_last_error_kind()) }
    }

    func acceleratorInUse() -> Accelerator {
        bb_chatterbox_get_accelerator(tts) == BB_ACCELERATOR_GPU ? .gpu : .cpu
    }

    func free() { bb_chatterbox_free(tts) }

    /// Returns the name of the voice in the file.
    func addVoice(at url: URL) throws -> String {
        guard bb_chatterbox_add_voice(tts, url.path) == 0 else {
            // Not as damage of the model, which an app would download again.
            throw BokbokError.engine(shortened(lastError(), from: [url.lastPathComponent]))
        }
        return voices().last ?? ""
    }

    /// Returns the name in the library's spelling.
    func removeVoice(_ name: String) throws -> String {
        let known = try checkedPlainVoice(name, among: voices())
        guard bb_chatterbox_remove_voice(tts, known) == 0 else {
            // Of the files, only the one with what was computed of the voice is touched.
            throw bb_last_error_kind() == BB_ERROR_FILE ? BokbokError.storage(lastError()) : .engine(lastError())
        }
        return known
    }
}

/// As `checkedVoice`, for a model that cannot mix voices. The exact name first: the library tells É from é, and an app
/// can add both.
func checkedPlainVoice(_ voice: String, among voices: [String]) throws -> String {
    guard let known = voices.first(where: { isSameVoice($0, voice) })
        ?? voices.first(where: { $0.lowercased() == voice.lowercased() })
    else {
        throw BokbokError.unknownVoice(voice)
    }
    return known
}

/// Makes the folder `root`, without a backup, since it is as private as the voices. The files of all models are in it, so
/// that the library finds all that was computed from a voice when it is removed. Deletes the folders that version 0.2.0
/// made there, one for each file of a model.
func makePrepared(_ root: URL) throws {
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    var (root, values) = (root, URLResourceValues())
    values.isExcludedFromBackup = true
    try root.setResourceValues(values)
    for file in try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey])
    where try file.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true {
        try? FileManager.default.removeItem(at: file)
    }
}

/// Not `root` itself: an engine that is open goes on writing there, and `root` is kept out of backups.
func deletePrepared(in root: URL) throws {
    guard FileManager.default.fileExists(atPath: root.path) else { return }
    for name in try FileManager.default.contentsOfDirectory(atPath: root.path) {
        do { try FileManager.default.removeItem(at: root.appendingPathComponent(name)) } catch CocoaError.fileNoSuchFile {}
    }
}

/// As the library compares names: it ignores the case of A to Z only.
func isSameVoice(_ a: String, _ b: String) -> Bool {
    func small(_ text: String) -> [UInt8] { text.utf8.map { (65...90).contains($0) ? $0 + 32 : $0 } }
    return small(a) == small(b)
}

private extension ChatterboxMethod {
    var native: Int32 {
        switch self {
        case .fast: BB_CHATTERBOX_FAST
        case .balanced: BB_CHATTERBOX_BALANCED
        case .original: BB_CHATTERBOX_ORIGINAL
        }
    }
}
