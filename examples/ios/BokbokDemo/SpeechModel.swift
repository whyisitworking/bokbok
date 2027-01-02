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
    @Published private(set) var model: DemoModel?
    @Published private(set) var downloaded: Set<DemoModel> = []
    /// The voices that were made here. Only Chatterbox Nano speaks with them.
    @Published private(set) var ownVoices = OwnVoices.names()
    @Published var text = "Hello there. This is Bokbok, speaking from an iPhone." {
        didSet { if text != oldValue { dropResult() } }
    }
    @Published var voice = "" { didSet { if voice != oldValue { dropResult() } } }
    @Published var speed: Float = 1 { didSet { if speed != oldValue { dropResult() } } }
    /// Whether the user wants the GPU. Chatterbox Nano runs on the CPU all the same.
    @Published var wantsGPU = false { didSet { if wantsGPU != oldValue { dropResult(); changeAccelerator() } } }
    /// What the engine uses now, and why that is not the GPU if it should be.
    @Published private(set) var accelerator = Accelerator.cpu
    @Published private(set) var acceleratorProblem: String?
    @Published private(set) var isSpeaking = false
    /// By the user, or by the system for a call or because of unplugged headphones.
    @Published private(set) var isPaused = false
    /// The text that is being spoken, and the word that is heard.
    @Published private(set) var spoken: (text: String, word: SpokenWord)?
    /// The latest, for the current model, text, voice and speed.
    @Published private(set) var result: SpeechResult?
    @Published private(set) var error: String?

    private var tts: (any SpeechEngine)?
    private var setup: Task<Void, Never>?
    /// An iPhone lets no app use the GPU there.
    private var isInBackground = false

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
        let latest = UserDefaults.standard.string(forKey: "model")
        if let latest = DemoModel.all.first(where: { $0.id == latest }), downloaded.contains(latest) { choose(latest) }
    }

    // MARK: Getting ready

    /// Opens the model, and downloads it before if necessary. Goes on where an earlier download stopped.
    func choose(_ chosen: DemoModel) {
        if canChoose, !(isReady && chosen == model) { open(chosen) }
    }

    private func open(_ chosen: DemoModel) {
        // Can still speak if the download is cancelled.
        let previous = isReady ? model : nil
        model = chosen
        state = downloaded.contains(chosen) ? .opening : .downloading(nil)
        setup = Task {
            do {
                // Returns at once if the files are there.
                let open = try await chosen.download { progress in
                    Task { @MainActor in self.show(progress) }
                }
                // Cancelled when all was there already: the engine that is open stays.
                try Task.checkCancellation()
                state = .opening
                tts?.close() // before the next one, which needs the memory
                tts = nil
                result = nil
                error = nil
                let tts = try await open(wantedAccelerator)
                self.tts = tts
                showAccelerator()
                // The app went to the background or came back while the model opened.
                if accelerator != wantedAccelerator { changeAccelerator() }
                if let tts = tts as? ChatterboxTTS { await addOwnVoices(to: tts) }
                showPauses(of: tts.states)
                // Silent: the first speech after opening is slower than the rest.
                for try await _ in tts.pieces(of: "Hello there.") {}
                if !tts.voices.contains(voice) { voice = tts.voices[0] }
                state = .ready
                UserDefaults.standard.set(chosen.id, forKey: "model")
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

    private func findDownloaded() { downloaded = Set(DemoModel.all.filter { $0.isDownloaded() }) }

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

    // MARK: GPU

    private var wantedAccelerator: Accelerator { wantsGPU && !isInBackground ? .gpu : .cpu }

    /// Call it with every new phase of the scene. The speech goes on with the CPU in the background, and with the GPU
    /// again in front.
    func sceneChanged(to phase: ScenePhase) {
        guard phase != .inactive, isInBackground != (phase == .background) else { return }
        isInBackground = phase == .background
        if wantsGPU { changeAccelerator() }
    }

    private func changeAccelerator() {
        guard let tts = tts as? BokbokTTS else { return }
        Task { [wantedAccelerator] in
            do { try await tts.use(wantedAccelerator) } catch { self.error = error.localizedDescription }
            showAccelerator()
        }
    }

    private func showAccelerator() {
        let tts = tts as? BokbokTTS
        (accelerator, acceleratorProblem) = (tts?.accelerator ?? .cpu, tts?.acceleratorProblem)
    }

    // MARK: Voices that were made here

    /// The names that are taken.
    var allVoices: [String] { ChatterboxModel.nano.voices.map(\.name) + ownVoices }

    /// One that cannot be read does not keep the others away.
    private func addOwnVoices(to tts: ChatterboxTTS) async {
        OwnVoices.deleteUnfinished()
        ownVoices = OwnVoices.names()
        for name in ownVoices {
            do { try await tts.addVoice(OwnVoices.url(of: name)) } catch {
                self.error = "The voice “\(name)” cannot be used: \(error.localizedDescription)"
            }
        }
    }

    /// For one that has just been made.
    func useOwnVoice(_ name: String) async {
        ownVoices = OwnVoices.names()
        do {
            try await (tts as? ChatterboxTTS)?.addVoice(OwnVoices.url(of: name))
            voice = name
        } catch { self.error = error.localizedDescription }
    }

    func deleteOwnVoice(_ name: String) {
        guard let tts = tts as? ChatterboxTTS else { return }
        if voice == name { voice = tts.voices[0] }
        Task {
            do {
                // Also deletes what was computed of it. A voice whose file is damaged is not there.
                if tts.voices.contains(name) { try await tts.removeVoice(name) }
                try OwnVoices.delete(name)
            } catch { self.error = error.localizedDescription }
            ownVoices = OwnVoices.names()
        }
    }

    /// Whether the engine has it, and not only a file that it cannot read.
    func canSpeak(with name: String) -> Bool { tts?.voices.contains(name) == true }

    // MARK: Speaking

    func speak() {
        guard let tts, canSpeak, !isSpeaking else { return }
        isSpeaking = true
        error = nil
        Task { [text, voice, speed, wantsGPU] in
            do {
                let result = try await tts.say(text, voice: voice, speed: speed) { word in
                    Task { @MainActor in self.show(word, of: text) }
                }
                // Nothing was said if it was stopped before the first sound.
                let isCurrent = text == self.text && voice == self.voice && speed == self.speed
                    && wantsGPU == self.wantsGPU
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
            showAccelerator() // the GPU can fail on the way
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
