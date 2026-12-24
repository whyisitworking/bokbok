import KittenOxide
import SwiftUI

struct ContentView: View {
    @StateObject private var model = SpeechModel()
    @FocusState private var isEditing: Bool
    @State private var showsLicences = false

    var body: some View {
        NavigationStack {
            Form {
                ModelSection(model: model)
                speech.disabled(!model.isReady)
            }
            .navigationTitle("Kitten")
            .scrollDismissesKeyboard(.interactively)
            .toolbar {
                Button("Licences", systemImage: "info.circle") { showsLicences = true }
            }
            .sheet(isPresented: $showsLicences) { LicencesView() }
        }
    }

    @ViewBuilder private var speech: some View {
        Section("Text") {
            // Not a TextField with a line limit: in a form, that grows to fit a long text when it loses focus.
            TextEditor(text: $model.text)
                .frame(height: 100)
                .foregroundStyle(model.isReady ? .primary : .tertiary) // it does not show that it is disabled
                .focused($isEditing)
                .accessibilityLabel("Something to say")
        }
        Section {
            Picker("Voice", selection: $model.voice) {
                // Kokoro's are codes, such as af_heart.
                ForEach(model.voices, id: \.self) { Text($0.contains("_") ? $0 : $0.capitalized).tag($0) }
            }
            LabeledContent("Speed") {
                HStack {
                    Slider(value: $model.speed, in: 0.7...2, step: 0.1) { Text("Speed") }
                    Text(model.speed, format: .number.precision(.fractionLength(1)))
                        .monospacedDigit()
                }
            }
        }
        Section {
            Toggle(isOn: Binding { model.isFast } set: { model.chooseFast($0) }) {
                Text("Fast mode")
                Text("Makes no difference on Apple devices").font(.caption)
            }
            .disabled(!model.canChoose)
        }
        Section {
            HStack {
                if model.isSpeaking {
                    if model.isPaused {
                        button("Resume", systemImage: "play.fill") { model.resume() }
                    } else {
                        button("Pause", systemImage: "pause.fill") { model.pause() }
                    }
                    Divider()
                    button("Stop", systemImage: "stop.fill") { model.stop() }
                } else {
                    button("Speak", systemImage: "play.fill") {
                        isEditing = false
                        model.speak()
                    }
                    .disabled(!model.canSpeak)
                }
            }
            .buttonStyle(.borderless) // otherwise a tap on the row presses both
            if model.isSpeaking { LabeledContent("Word", value: model.word) }
        }
        // Nothing was said if it was stopped before the first sound.
        if let result = model.result, result.audio > .zero, let name = model.model?.rawValue {
            TimingSection(result: result, model: name)
        }
        if let error = model.error {
            Section { ErrorLabel(error) }
        }
    }

    private func button(_ title: String, systemImage: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: systemImage).font(.headline).frame(maxWidth: .infinity)
        }
    }
}

/// The models there are, and how far the chosen one is.
private struct ModelSection: View {
    @ObservedObject var model: SpeechModel

    private let models: [(model: KittenModel, name: String, voices: Int)] = [
        (.nano, "KittenTTS nano", 10),
        (.pico, "KittenTTS pico", 4),
        (.mini, "KittenTTS mini", 11),
        (.kokoro, "Kokoro", 28),
    ]

    var body: some View {
        Section {
            ForEach(models, id: \.model) { row($0.model, $0.name, voices: $0.voices) }
            progress
        } header: {
            Text("Model")
        } footer: {
            Text("Choosing a model downloads it once, from Hugging Face. After that, it works offline.")
        }
    }

    private func row(_ choice: KittenModel, _ name: String, voices: Int) -> some View {
        Button { model.choose(choice) } label: {
            HStack {
                VStack(alignment: .leading) {
                    Text(name)
                    Text("\(voices) voices, \(megabytes(choice.downloadSize))")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if choice == model.model {
                    Image(systemName: "checkmark").foregroundStyle(.tint)
                } else if !model.downloaded.contains(choice) {
                    Image(systemName: "arrow.down.circle").foregroundStyle(.tint).accessibilityLabel("Download")
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(choice == model.model ? .isSelected : [])
        .disabled(!model.canChoose)
    }

    @ViewBuilder private var progress: some View {
        switch model.state {
        case .noModel, .ready:
            EmptyView()
        case .downloading(let progress):
            ProgressView(value: progress?.fraction ?? 0) {
                Text("Downloading. Keep the app open.")
            } currentValueLabel: {
                Text("\(megabytes(progress?.received ?? 0)) of \(size)").monospacedDigit()
            }
            // What has arrived is kept.
            Button("Cancel", role: .cancel) { model.cancelDownload() }
        case .opening:
            ProgressView("Opening the voices").frame(maxWidth: .infinity)
        case .failed(let message):
            ErrorLabel(message)
            again("Retry", systemImage: "arrow.clockwise")
        case .damaged(let message):
            ErrorLabel(message)
            again("Download again (\(size))", systemImage: "arrow.down.circle")
        }
    }

    private var size: String { megabytes(model.model?.downloadSize ?? 0) }

    @ViewBuilder private func again(_ title: String, systemImage: String) -> some View {
        if let choice = model.model { Button(title, systemImage: systemImage) { model.choose(choice) } }
    }

    private func megabytes(_ bytes: Int64) -> String {
        bytes.formatted(.byteCount(style: .file, allowedUnits: .mb, spellsOutZero: false))
    }
}

private struct ErrorLabel: View {
    let message: String

    init(_ message: String) { self.message = message }

    var body: some View {
        Label(message, systemImage: "exclamationmark.triangle").foregroundStyle(.red)
    }
}

private struct TimingSection: View {
    let result: SpeechResult
    let model: String

    var body: some View {
        Section {
            row("Speech", result.audio / .seconds(1), "s", digits: 2)
            row("Computing", result.computing / .milliseconds(1), "ms", digits: 0)
            row("First audio after", result.firstAudio / .milliseconds(1), "ms", digits: 0)
            row("Faster than real time", result.audio / result.computing, "×", digits: 1)
        } header: {
            Text("Timing")
        } footer: {
            Text("""
                \(model) on two threads. Shown once the speech has been heard; after Stop, for the part that was \
                ready. A simulator uses the Mac's processor, so only a real iPhone gives iPhone numbers.
                """)
        }
    }

    private func row(_ name: LocalizedStringKey, _ value: Double, _ unit: String, digits: Int) -> some View {
        LabeledContent(name) {
            Text("\(value, format: .number.precision(.fractionLength(digits))) \(unit)").monospacedDigit()
        }
    }
}

private struct LicencesView: View {
    @Environment(\.dismiss) private var dismiss

    /// In parts, because the text is too long to lay out at once.
    private let paragraphs = KittenTTS.licences.components(separatedBy: "\n\n")

    var body: some View {
        NavigationStack {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    ForEach(paragraphs.indices, id: \.self) { Text(paragraphs[$0]) }
                }
                .font(.footnote)
                .padding()
            }
            .navigationTitle("Licences")
            .toolbar { Button("Done") { dismiss() } }
        }
    }
}
