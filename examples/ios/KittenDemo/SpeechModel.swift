import KittenOxide
import SwiftUI

/// Gets a model onto the device, and speaks with it.
@MainActor
final class SpeechModel: ObservableObject {
    enum State {
        case noModel
        /// Without a progress until the first bytes.
        case downloading(DownloadProgress?)
        case opening
        case ready
        case failed(String)
        /// The files are of no use, and have to be downloaded again.
        case damaged(String)
    }

    @Published private(set) var state = State.noModel
    /// The model that speaks, or that is on its way.
    @Published private(set) var model: KittenModel?
    @Published private(set) var downloaded: Set<KittenModel> = []
    @Published var text = "Hello there. This is Kitten, speaking from an iPhone."
    @Published var voice = ""
    @Published var speed: Float = 1
    @Published private(set) var voices: [String] = []
    /// Another mode needs another engine.
    @Published private(set) var isFast = false
    @Published private(set) var isSpeaking = false
    /// By the user, or by the system for a call or because of unplugged headphones.
    @Published private(set) var isPaused = false
    /// What is being heard.
    @Published private(set) var word = ""
    @Published private(set) var result: SpeechResult?
    @Published private(set) var error: String?

    private var tts: KittenTTS?
    private var setup: Task<Void, Never>?

    var isReady: Bool { if case .ready = state { true } else { false } }
    var canSpeak: Bool { isReady && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    /// Not while another one is on its way.
    var canChoose: Bool {
        switch state {
        case .downloading, .opening: false
        default: !isSpeaking
        }
    }

    init() {
        findDownloaded()
        // Open the latest one at once if it is still there; if not, the user decides about the large download.
        let latest = UserDefaults.standard.string(forKey: "model").flatMap(KittenModel.init)
        if let latest, downloaded.contains(latest) { choose(latest) }
    }

    // MARK: Getting ready

    /// Opens the model, and downloads it before if necessary. Goes on where an earlier download stopped.
    func choose(_ chosen: KittenModel) {
        if canChoose, !(isReady && chosen == model) { open(chosen) }
    }

    func chooseFast(_ isFast: Bool) {
        guard canChoose, isFast != self.isFast else { return }
        self.isFast = isFast
        guard isReady, let model else { return }
        findDownloaded()
        if downloaded.contains(model) { return open(model) }
        // Otherwise this would download it without asking.
        tts?.close()
        tts = nil
        self.model = nil
        state = .noModel
    }

    private func open(_ chosen: KittenModel) {
        // Can still speak if the download is cancelled.
        let previous = isReady ? model : nil
        model = chosen
        state = downloaded.contains(chosen) ? .opening : .downloading(nil)
        setup = Task {
            do {
                // Returns at once if the files are there.
                let files = try await chosen.download { progress in
                    Task { @MainActor in self.show(progress) }
                }
                state = .opening
                tts?.close() // before the next one, which needs the memory
                tts = nil
                result = nil
                error = nil
                let tts = try await KittenTTS(files, precision: isFast ? .fast : .exact, interruptions: .pause)
                self.tts = tts
                showPauses(of: tts.states)
                voices = tts.voices
                if !voices.contains(voice) { voice = voices[0] }
                state = .ready
                UserDefaults.standard.set(chosen.rawValue, forKey: "model")
            } catch is CancellationError {
                model = previous
                state = previous == nil ? .noModel : .ready
            } catch {
                if case KittenError.modelDamaged = error {
                    await dropDamaged(error)
                } else {
                    state = .failed(error.localizedDescription)
                }
            }
            findDownloaded()
        }
    }

    func cancelDownload() { setup?.cancel() }

    private func findDownloaded() { downloaded = Set(KittenModel.allCases.filter { $0.isDownloaded() }) }

    /// Some damage shows when the model is opened, and some only when it speaks.
    private func dropDamaged(_ error: any Error) async {
        tts = nil
        // Otherwise the next download would find these files, and return them again.
        try? await model?.deleteDownload()
        findDownloaded()
        state = .damaged(error.localizedDescription)
    }

    private func show(_ progress: DownloadProgress) {
        // The last ones may arrive late.
        if case .downloading = state { state = .downloading(progress) }
    }

    // MARK: Speaking

    func speak() {
        guard let tts, canSpeak, !isSpeaking else { return }
        isSpeaking = true
        error = nil
        result = nil
        Task {
            do {
                result = try await tts.speak(text, voice: voice, speed: speed) { word in
                    Task { @MainActor in self.show(word) }
                }
            } catch KittenError.replaced {
                // A newer text. Nothing to explain.
            } catch {
                if case KittenError.modelDamaged = error {
                    await dropDamaged(error)
                } else {
                    self.error = error.localizedDescription
                }
            }
            isSpeaking = false
            word = ""
        }
    }

    private func show(_ word: SpokenWord) {
        // The last one may arrive late.
        if isSpeaking { self.word = word.text }
    }

    func stop() { tts?.stop() }

    func pause() { tts?.pause() }

    func resume() {
        guard let tts else { return }
        error = nil
        Task {
            if await !tts.resume(), tts.state == .paused { error = "There can be no sound now. Try again later." }
        }
    }

    /// Until the engine is closed.
    private func showPauses(of states: AsyncStream<SpeechState>) {
        Task { [weak self] in
            for await state in states { self?.isPaused = state == .paused }
        }
    }
}
