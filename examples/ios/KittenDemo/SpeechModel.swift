import AVFoundation
import SwiftUI

@MainActor
final class SpeechModel: ObservableObject {
    @Published var text = "Hello there. This is Kitten, speaking from an iPhone."
    @Published var voice = ""
    @Published var speed: Float = 1
    @Published private(set) var voices: [String] = []
    @Published private(set) var isSpeaking = false
    @Published private(set) var timing: SpeechTiming?
    @Published private(set) var error: String?

    private var tts: KittenTTS?
    private let player = AudioPlayer()
    private var speech: Task<Void, Never>?

    var canSpeak: Bool { tts != nil && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    func load() async {
        guard tts == nil else { return }
        do {
            let tts = try await Task.detached { try KittenTTS() }.value
            self.tts = tts
            voices = tts.voices
            voice = voices.first ?? ""
        } catch {
            self.error = error.localizedDescription
        }
    }

    func speak() {
        guard let tts, canSpeak, !isSpeaking else { return }
        isSpeaking = true
        error = nil
        timing = nil
        speech = Task { [text, voice, speed, player] in
            do {
                try player.start()
                timing = try await tts.speak(text, voice: voice, speed: speed) { player.play($0) }
                if !Task.isCancelled { await player.playToEnd() }
            } catch is CancellationError {
                // stopped by the user
            } catch {
                self.error = error.localizedDescription
            }
            player.stop()
            isSpeaking = false
        }
    }

    func stop() {
        speech?.cancel()
        player.stop()
    }

    /// A phone call or a change of headphones stops the audio engine, so give up on the current text.
    func watchForInterruptions() async {
        await withTaskGroup(of: Void.self) { group in
            for name in [AVAudioSession.interruptionNotification, .AVAudioEngineConfigurationChange] {
                group.addTask {
                    for await _ in NotificationCenter.default.notifications(named: name).map({ _ in () }) {
                        await self.stop()
                    }
                }
            }
        }
    }
}
