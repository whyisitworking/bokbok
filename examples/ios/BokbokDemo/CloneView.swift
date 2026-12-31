import AVFoundation
import Bokbok
import SwiftUI

/// Makes a voice from a recording: read a text aloud, listen, give it a name.
struct CloneView: View {
    @ObservedObject var model: SpeechModel

    @StateObject private var recorder = VoiceRecorder()
    @StateObject private var maker = VoiceMaker()
    @State private var name = ""
    @FocusState private var isNaming: Bool
    @Environment(\.dismiss) private var dismiss
    @Environment(\.openURL) private var openURL

    /// About 15 seconds.
    private let script = """
        The rain had stopped by noon, and the whole street smelled of wet leaves. I opened the window, made some tea, and \
        listened. Somewhere, a neighbour was practising the piano. Do you know that feeling, when nothing is urgent? I \
        wish it would last all week!
        """

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Text("Only record your own voice, or one you may use.").fontWeight(.semibold)
                    Text("The recording and the voice stay on this device.").font(.caption).foregroundStyle(.secondary)
                }
                Section("Read this aloud") {
                    Text(script).font(.title3).padding(.vertical, 4)
                }
                Section { recording }.disabled(maker.isBusy)
                if recorder.recording != nil { Section { making } }
            }
            .scrollDismissesKeyboard(.interactively)
            .navigationTitle("Your own voice")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() }.disabled(maker.isMaking) }
            }
        }
        .tint(.primary)
        .interactiveDismissDisabled(recorder.isRecording || recorder.recording != nil || maker.isBusy)
        .onDisappear {
            maker.cancel()
            recorder.drop()
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { news in
            let type = news.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            if type == AVAudioSession.InterruptionType.began.rawValue { interrupted() }
        }
        .onReceive(NotificationCenter.default.publisher(for: .AVAudioEngineConfigurationChange)) { news in
            let engine = news.object as? AVAudioEngine
            Task { @MainActor in recorder.engineChanged(engine) }
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didEnterBackgroundNotification)) { _ in
            interrupted()
        }
    }

    /// The news can come on any thread.
    private func interrupted() { Task { @MainActor in recorder.interrupt() } }

    // MARK: Recording

    @ViewBuilder private var recording: some View {
        HStack(spacing: 16) {
            Text("\(recorder.seconds, format: .number.precision(.fractionLength(1))) s")
                .monospacedDigit()
                .accessibilityLabel("\(Int(recorder.seconds)) seconds")
            ProgressView(value: recorder.level).accessibilityLabel("Level")
        }
        if recorder.isRecording {
            action("Stop", "stop.fill") { recorder.stop() }
            Text("It stops by itself after 30 seconds.").font(.caption).foregroundStyle(.secondary)
        } else {
            if recorder.recording != nil {
                action(recorder.isPlaying ? "Stop" : "Listen", recorder.isPlaying ? "stop.fill" : "play.fill") {
                    recorder.isPlaying ? recorder.stopPlaying() : recorder.play()
                }
            }
            action(recorder.recording == nil ? "Record" : "Record again", "mic.fill") {
                maker.error = nil
                recorder.record()
            }
        }
        switch recorder.problem {
        case .notAllowed:
            ErrorLabel("Bokbok may not use the microphone. Allow it in Settings, and record then.")
            action("Open Settings", "gear") { URL(string: UIApplication.openSettingsURLString).map { openURL($0) } }
        case .other(let message): ErrorLabel(message)
        case nil: EmptyView()
        }
    }

    // MARK: Making the voice

    @ViewBuilder private var making: some View {
        TextField("Name of the voice", text: $name)
            .focused($isNaming)
            .submitLabel(.done)
            .disabled(maker.isBusy)
        if let problem = nameProblem { ErrorLabel(problem) }
        switch maker.state {
        case .waiting:
            if maker.needsDownload {
                Text("Making voices needs one more file, of \(megabytes(ChatterboxCloning.downloadSize)). It is downloaded "
                    + "once, from Hugging Face.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            action(maker.needsDownload ? "Download and make the voice" : "Make the voice", "person.wave.2") { make() }
                .disabled(trimmedName.isEmpty || nameProblem != nil)
        case .downloading(let progress):
            HStack {
                Text("\(megabytes(progress?.received ?? 0)) of \(megabytes(ChatterboxCloning.downloadSize))")
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                Spacer()
                // What has arrived is kept.
                Button("Cancel") { maker.cancel() }.buttonStyle(.borderless).font(.subheadline.weight(.medium))
            }
            ProgressView(value: progress?.fraction ?? 0)
        case .making:
            HStack(spacing: 12) {
                ProgressView()
                Text("Making the voice")
            }
        }
        if let error = maker.error { ErrorLabel(error) }
    }

    private var trimmedName: String { name.trimmingCharacters(in: .whitespacesAndNewlines) }

    private var nameProblem: String? {
        if model.allVoices.contains(where: { $0.lowercased() == trimmedName.lowercased() }) {
            return "There is a voice with this name already."
        }
        return trimmedName.utf8.count > 64 ? "This name is too long." : nil
    }

    private func make() {
        guard let recording = recorder.recording else { return }
        isNaming = false
        recorder.stopPlaying()
        maker.make(trimmedName, from: recording) { name in
            recorder.drop() // no longer needed
            await model.useOwnVoice(name)
            dismiss()
        }
    }

    private func action(_ title: String, _ image: String, _ act: @escaping () -> Void) -> some View {
        Button(action: act) { Label(title, systemImage: image).fontWeight(.medium) }
    }
}

/// Gets the file for making voices, and makes one.
@MainActor
private final class VoiceMaker: ObservableObject {
    enum State {
        case waiting
        /// Without a progress until the first bytes.
        case downloading(DownloadProgress?)
        case making
    }

    @Published private(set) var state = State.waiting
    @Published private(set) var needsDownload = !ChatterboxCloning.isDownloaded()
    @Published var error: String?
    private var work: Task<Void, Never>?

    var isBusy: Bool { if case .waiting = state { false } else { true } }
    var isMaking: Bool { if case .making = state { true } else { false } }

    func make(
        _ name: String, from recording: VoiceRecorder.Recording, whenDone: @escaping @MainActor (String) async -> Void
    ) {
        guard !isBusy else { return }
        error = nil
        state = .downloading(nil)
        work = Task {
            do {
                // Returns at once if the file is there.
                let files = try await ChatterboxCloning.download { progress in
                    Task { @MainActor in self.show(progress) }
                }
                try Task.checkCancellation()
                state = .making
                try OwnVoices.makeFolder()
                try await files.makeVoice(
                    samples: recording.samples, sampleRate: Int(recording.sampleRate), name: name,
                    to: OwnVoices.url(of: name))
                await whenDone(name)
            } catch is CancellationError {
                // By the user. Nothing to explain.
            } catch {
                // Otherwise the next download would find this file, and return it again.
                if case BokbokError.modelDamaged = error { try? await ChatterboxCloning.deleteDownload() }
                self.error = error.localizedDescription
            }
            state = .waiting
            needsDownload = !ChatterboxCloning.isDownloaded()
        }
    }

    /// Only the download: making a voice takes a moment, and cannot be stopped.
    func cancel() { if case .downloading = state { work?.cancel() } }

    private func show(_ progress: DownloadProgress) {
        // The last ones may arrive late.
        if case .downloading = state { state = .downloading(progress) }
    }
}
