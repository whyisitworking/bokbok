import SwiftUI

struct ContentView: View {
    @StateObject private var model = SpeechModel()
    @FocusState private var isEditing: Bool
    @State private var showsLicences = false

    private var isButtonEnabled: Bool { model.isSpeaking || model.canSpeak }

    var body: some View {
        NavigationStack {
            Form {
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
                }
                if let timing = model.timing {
                    TimingSection(timing: timing)
                }
                if let error = model.error {
                    Section { Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.red) }
                }
            }
            .navigationTitle("Kitten")
            .scrollDismissesKeyboard(.interactively)
            .toolbar {
                Button("Licences", systemImage: "info.circle") { showsLicences = true }
            }
            .sheet(isPresented: $showsLicences) { LicencesView() }
        }
        .task { await model.load() }
        .task { await model.watchForInterruptions() }
    }
}

private struct TimingSection: View {
    let timing: SpeechTiming

    var body: some View {
        Section {
            row("Speech", timing.audio, "s", digits: 2)
            row("Computing", timing.computing * 1000, "ms", digits: 0)
            row("First audio after", timing.firstAudio * 1000, "ms", digits: 0)
            if timing.audio > 0, timing.computing > 0 {
                row("Faster than real time", timing.audio / timing.computing, "×", digits: 1)
            }
        } header: {
            Text("Timing")
        } footer: {
            Text("nano on two threads. A simulator uses the Mac's processor, so only a real iPhone gives iPhone numbers.")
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

    private let files = (Bundle.main.urls(forResourcesWithExtension: nil, subdirectory: "Licences") ?? [])
        .sorted { $0.lastPathComponent < $1.lastPathComponent }

    var body: some View {
        NavigationStack {
            List(files, id: \.self) { file in
                NavigationLink(file.deletingPathExtension().lastPathComponent) {
                    ScrollView {
                        Text((try? String(contentsOf: file, encoding: .utf8)) ?? "Cannot read this file.")
                            .font(.footnote)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding()
                    }
                }
            }
            .navigationTitle("Licences")
            .toolbar { Button("Done") { dismiss() } }
        }
    }
}
