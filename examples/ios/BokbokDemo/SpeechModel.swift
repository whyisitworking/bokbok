import Bokbok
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
    @Published private(set) var model: BokbokModel?
    @Published private(set) var downloaded: Set<BokbokModel> = []
    @Published var text = "Hello there. This is Bokbok, speaking from an iPhone." {
        didSet { if text != oldValue { dropResult() } }
    }
    @Published var voice = "" { didSet { if voice != oldValue { dropResult() } } }
    @Published var speed: Float = 1 { didSet { if speed != oldValue { dropResult() } } }
    @Published private(set) var isSpeaking = false
    /// By the user, or by the system for a call or because of unplugged headphones.
    @Published private(set) var isPaused = false
    /// The text that is being spoken, and the word that is heard.
    @Published private(set) var spoken: (text: String, word: SpokenWord)?
    /// The latest, for the current model, text, voice and speed.
    @Published private(set) var result: SpeechResult?
    @Published private(set) var error: String?

    private var tts: BokbokTTS?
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
        let latest = UserDefaults.standard.string(forKey: "model").flatMap(BokbokModel.init)
        if let latest, downloaded.contains(latest) { choose(latest) }
    }

    // MARK: Getting ready

    /// Opens the model, and downloads it before if necessary. Goes on where an earlier download stopped.
    func choose(_ chosen: BokbokModel) {
        if canChoose, !(isReady && chosen == model) { open(chosen) }
    }

    private func open(_ chosen: BokbokModel) {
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
                // Cancelled when all was there already: the engine that is open stays.
                try Task.checkCancellation()
                state = .opening
                tts?.close() // before the next one, which needs the memory
                tts = nil
                result = nil
                error = nil
                let tts = try await BokbokTTS(files, interruptions: .pause)
                self.tts = tts
                showPauses(of: tts.states)
                // Silent: the first speech after opening is slower than the rest.
                for try await _ in tts.stream("Hello there.") {}
                if !tts.voices.contains(voice) { voice = tts.voices[0] }
                state = .ready
                UserDefaults.standard.set(chosen.rawValue, forKey: "model")
            } catch is CancellationError {
                model = previous
                state = previous == nil ? .noModel : .ready
            } catch {
                if case BokbokError.modelDamaged = error {
                    await dropDamaged(error)
                } else {
                    state = .failed(error.localizedDescription)
                }
            }
            findDownloaded()
        }
    }

    func cancelDownload() {
        // Later than that, there is no engine to go back to.
        if case .downloading = state { setup?.cancel() }
    }

    private func dropResult() {
        if result != nil { withAnimation(.lively) { result = nil } }
    }

    private func findDownloaded() { downloaded = Set(BokbokModel.allCases.filter { $0.isDownloaded() }) }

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
        Task { [text, voice, speed] in
            do {
                let result = try await tts.speak(text, voice: voice, speed: speed) { word in
                    Task { @MainActor in self.show(word, of: text) }
                }
                // Nothing was said if it was stopped before the first sound.
                let isCurrent = text == self.text && voice == self.voice && speed == self.speed
                if result.audio > .zero, isCurrent { withAnimation(.lively) { self.result = result } }
            } catch BokbokError.replaced {
                // A newer text. Nothing to explain.
            } catch {
                if case BokbokError.modelDamaged = error {
                    await dropDamaged(error)
                } else {
                    self.error = error.localizedDescription
                }
            }
            isSpeaking = false
            spoken = nil
        }
    }

    private func show(_ word: SpokenWord, of text: String) {
        // The last one may arrive late.
        if isSpeaking { spoken = (text, word) }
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
