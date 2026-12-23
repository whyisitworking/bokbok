import KittenOxide
import SwiftUI

/// Gets nano onto the device, and speaks with it.
@MainActor
final class SpeechModel: ObservableObject {
    enum State {
        case notDownloaded
        /// Without a progress until the first bytes.
        case downloading(DownloadProgress?)
        case failed(String)
        case loading
        case ready
    }

    let nano = KittenModel.nano

    @Published private(set) var state: State
    @Published var text = "Hello there. This is Kitten, speaking from an iPhone."
    @Published var voice = ""
    @Published var speed: Float = 1
    @Published private(set) var voices: [String] = []
    @Published private(set) var isSpeaking = false
    @Published private(set) var result: SpeechResult?
    @Published private(set) var error: String?

    private var tts: KittenTTS?
    private var setup: Task<Void, Never>?

    var canSpeak: Bool { !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    init() {
        state = .notDownloaded
        // Otherwise wait for the button: the user decides about a large download.
        if nano.isDownloaded() {
            state = .loading
            open()
        }
    }

    // MARK: Getting ready

    /// Goes on where an earlier download stopped.
    func download() {
        state = .downloading(nil)
        open()
    }

    func cancelDownload() { setup?.cancel() }

    private func open() {
        setup = Task {
            do {
                // Returns at once if the files are there.
                let files = try await nano.download { progress in
                    Task { @MainActor in self.show(progress) }
                }
                state = .loading
                let tts = try await KittenTTS(files)
                self.tts = tts
                voices = tts.voices
                voice = tts.voices[0]
                state = .ready
            } catch is CancellationError {
                state = .notDownloaded
            } catch {
                state = .failed(error.localizedDescription)
            }
        }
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
                result = try await tts.speak(text, voice: voice, speed: speed)
            } catch KittenError.interrupted {
                // A phone call, or headphones that were unplugged. Nothing to explain.
            } catch {
                self.error = error.localizedDescription
            }
            isSpeaking = false
        }
    }

    func stop() { tts?.stop() }
}
