import KittenOxide
import SwiftUI

struct ContentView: View {
    @StateObject private var model = SpeechModel()
    @FocusState private var isEditing: Bool
    @State private var showsLicences = false

    private var isButtonEnabled: Bool { model.isSpeaking || model.canSpeak }

    var body: some View {
        NavigationStack {
            Form {
                if case .ready = model.state { speech } else { SetupSection(model: model) }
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
                .frame(height: 160)
                .focused($isEditing)
                .accessibilityLabel("Something to say")
        }
        Section {
            Picker("Voice", selection: $model.voice) {
                ForEach(model.voices, id: \.self) { Text($0.capitalized).tag($0) }
            }
            LabeledContent("Speed") {
                HStack {
                    Slider(value: $model.speed, in: 0.5...2, step: 0.1) { Text("Speed") }
                    Text(model.speed, format: .number.precision(.fractionLength(1)))
                        .monospacedDigit()
                }
            }
        }
        Section {
            Button {
                isEditing = false
                model.isSpeaking ? model.stop() : model.speak()
            } label: {
                Label(model.isSpeaking ? "Stop" : "Speak", systemImage: model.isSpeaking ? "stop.fill" : "play.fill")
                    .font(.headline)
                    .frame(maxWidth: .infinity)
                    .foregroundStyle(isButtonEnabled ? AnyShapeStyle(.tint) : AnyShapeStyle(.tertiary))
            }
            .disabled(!isButtonEnabled)
            if model.isSpeaking { LabeledContent("Word", value: model.word) }
        }
        // Nothing was said if it was stopped before the first sound.
        if let result = model.result, result.audio > .zero {
            TimingSection(result: result)
        }
        if let error = model.error {
            Section { ErrorLabel(error) }
        }
    }
}

/// Everything before the first word: the download, and opening the model.
private struct SetupSection: View {
    @ObservedObject var model: SpeechModel

    private var size: String { megabytes(model.nano.downloadSize) }

    var body: some View {
        switch model.state {
        case .notDownloaded:
            Section {
                Button("Download (\(size))", systemImage: "arrow.down.circle") { model.download() }
            } footer: {
                Text("The voices are downloaded once, from Hugging Face. After that, the app works offline.")
            }
        case .downloading(let progress):
            Section {
                ProgressView(value: progress?.fraction ?? 0) {
                    Text("Downloading")
                } currentValueLabel: {
                    Text("\(megabytes(progress?.received ?? 0)) of \(size)").monospacedDigit()
                }
                Button("Cancel", role: .cancel) { model.cancelDownload() }
            } footer: {
                Text("Keep the app open. What has arrived is kept if you cancel.")
            }
        case .failed(let message):
            Section {
                ErrorLabel(message)
                Button("Retry", systemImage: "arrow.clockwise") { model.download() }
            }
        case .damaged(let message):
            Section {
                ErrorLabel(message)
                Button("Download again (\(size))", systemImage: "arrow.down.circle") { model.download() }
            }
        case .loading:
            Section { ProgressView("Opening the voices").frame(maxWidth: .infinity) }
        case .ready:
            EmptyView()
        }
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
                nano on two threads. Shown once the speech has been heard; after Stop, for the part that was ready. \
                A simulator uses the Mac's processor, so only a real iPhone gives iPhone numbers.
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
