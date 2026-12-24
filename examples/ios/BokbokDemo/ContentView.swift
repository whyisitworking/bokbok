import Bokbok
import SwiftUI

struct ContentView: View {
    @StateObject private var model = SpeechModel()
    @FocusState private var isEditing: Bool
    @State private var showsLicences = false
    @State private var showsVoices = false

    var body: some View {
        Form {
            Group {
                Section { header }
                ModelSection(model: model)
                Section("Text") { text }
                if let result = model.result {
                    Section { Timing(result: result) }
                }
                if let error = model.error {
                    Section { ErrorLabel(error) }
                }
                Section { options }.disabled(!model.isReady)
            }
            .listRowInsets(EdgeInsets(top: 9, leading: 16, bottom: 9, trailing: 16))
        }
        .compactSections()
        .scrollDismissesKeyboard(.interactively)
        .safeAreaInset(edge: .bottom) { buttons }
        .sheet(isPresented: $showsLicences) { LicencesView() }
        .sheet(isPresented: $showsVoices) {
            if let voices = model.model?.voices { VoicePicker(voices: voices, selection: $model.voice) }
        }
        .tint(.primary) // black and white, like the Android demo
    }

    private var header: some View {
        HStack {
            Text("Bokbok").font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
            Spacer()
            Button("Licences") { showsLicences = true }.buttonStyle(.borderless).font(.subheadline.weight(.medium))
        }
        .listRowBackground(Color.clear)
    }

    /// The text to edit, and while it is spoken, the same text with the word that is heard.
    @ViewBuilder private var text: some View {
        if let spoken = model.spoken {
            Text(highlighted(spoken.word.source, in: spoken.text))
                .font(.title3)
                .frame(maxWidth: .infinity, minHeight: 84, alignment: .topLeading)
                .padding(.top, 8) // where the editor has its first line
                .padding(.leading, 5)
        } else {
            // Not a TextField with a line limit: in a form, that grows to fit a long text when it loses focus.
            TextEditor(text: $model.text)
                .font(.title3)
                .frame(height: 92)
                .foregroundStyle(model.isReady ? .primary : .tertiary) // it does not show that it is disabled
                .focused($isEditing)
                .disabled(!model.isReady)
                .accessibilityLabel("Something to say")
        }
    }

    private func highlighted(_ word: Range<String.Index>, in text: String) -> AttributedString {
        var result = AttributedString(text)
        if let range = Range(word, in: result) {
            result[range].backgroundColor = .primary
            result[range].foregroundColor = Color(.systemBackground)
        }
        return result
    }

    @ViewBuilder private var options: some View {
        Button { showsVoices = true } label: {
            HStack {
                Text("Voice")
                Spacer()
                Text(voiceTitle(model.voice)).foregroundStyle(.secondary)
                Image(systemName: "chevron.up.chevron.down").font(.caption).foregroundStyle(.secondary)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        HStack(spacing: 16) {
            Text("Speed")
            Slider(value: $model.speed, in: 0.7...2) { Text("Speed") }
            Text("\(model.speed, format: .number.precision(.fractionLength(1)))×")
                .monospacedDigit()
                .foregroundStyle(.secondary)
        }
    }

    /// Always in reach, below everything that scrolls.
    private var buttons: some View {
        SpeakButtons(model: model, split: model.isSpeaking ? 1 : 0) { isEditing = false }
            .animation(.lively, value: model.isSpeaking)
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
            .background(Color(.systemGroupedBackground))
    }
}

extension Animation {
    /// Starts fast, and goes a little too far before it settles.
    static let lively = spring(response: 0.45, dampingFraction: 0.72)
}

/// Speak turns into Stop, and Pause grows beside it.
private struct SpeakButtons: View, Animatable {
    @ObservedObject var model: SpeechModel
    /// From 0, only Speak, to 1, Pause and Stop. The one value that is animated, so that all parts move together.
    var split: Double
    let willSpeak: () -> Void

    @ScaledMetric private var height: CGFloat = 58

    var animatableData: Double {
        get { split }
        set { split = newValue }
    }

    var body: some View {
        GeometryReader { bar in
            let half = (bar.size.width - 12) / 2
            let split = max(split, 0) // the way back goes a little too far as well
            HStack(spacing: 12 * split) {
                Button { model.isPaused ? model.resume() : model.pause() } label: {
                    text(model.isPaused ? "Resume" : "Pause")
                        .foregroundStyle(Color.primary)
                        .frame(width: half * split, height: height)
                        .background(Color(.systemGray4))
                        .clipShape(.capsule)
                }
                .opacity(split)
                .disabled(!model.isSpeaking)
                .accessibilityHidden(!model.isSpeaking)
                Button {
                    willSpeak()
                    model.isSpeaking ? model.stop() : model.speak()
                } label: {
                    ZStack {
                        text("Speak").opacity(1 - split)
                        text("Stop").opacity(split)
                    }
                    .foregroundStyle(Color(.systemBackground))
                    .frame(width: bar.size.width - (half + 12) * split, height: height)
                    .background(.primary, in: .capsule)
                    .contentShape(.capsule)
                }
                .disabled(!model.isSpeaking && !model.canSpeak)
                .opacity(model.isSpeaking || model.canSpeak ? 1 : 0.3)
                .accessibilityLabel(model.isSpeaking ? "Stop" : "Speak")
            }
            .buttonStyle(PillStyle())
            .transaction { $0.animation = nil }
        }
        .frame(height: height)
    }

    /// Never cut or wrapped while a button changes its width.
    private func text(_ title: String) -> some View { Text(title).font(.headline).fixedSize() }
}

private struct PillStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.opacity(configuration.isPressed ? 0.8 : 1)
    }
}

private extension View {
    @ViewBuilder func compactSections() -> some View {
        if #available(iOS 17, *) { listSectionSpacing(18).contentMargins(.top, 0, for: .scrollContent) } else { self }
    }
}

/// The models there are. The chosen one shows in its own row how far it is.
private struct ModelSection: View {
    @ObservedObject var model: SpeechModel

    private let models: [(model: BokbokModel, name: String, voices: Int)] = [
        (.pico, "KittenTTS pico", 4),
        (.nano, "KittenTTS nano", 10),
        (.mini, "KittenTTS mini", 11),
        (.kokoro, "Kokoro", 28),
    ]

    var body: some View {
        Section("Model") {
            ForEach(models, id: \.model) { row($0.model, $0.name, voices: $0.voices) }
            if case .noModel = model.state {
                Text("Choosing a model downloads it once, from Hugging Face. After that, it works offline.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func row(_ choice: BokbokModel, _ name: String, voices: Int) -> some View {
        let isChosen = choice == model.model
        let state = isChosen ? model.state : nil
        return VStack(spacing: 8) {
            HStack {
                // After an error, this tries again.
                Button { model.choose(choice) } label: {
                    HStack {
                        VStack(alignment: .leading) {
                            Text(name).fontWeight(isChosen ? .semibold : .regular)
                            caption(state, size: megabytes(choice.downloadSize), voices: voices)
                        }
                        Spacer()
                        mark(state, isDownloaded: model.downloaded.contains(choice))
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(isChosen ? .isSelected : [])
                .disabled(!model.canChoose && !isChosen) // the chosen one stays bright
                if case .downloading = state {
                    // What has arrived is kept.
                    Button("Cancel") { model.cancelDownload() }
                        .buttonStyle(.borderless)
                        .font(.subheadline.weight(.medium))
                }
            }
            if case .downloading(let progress) = state { ProgressView(value: progress?.fraction ?? 0) }
        }
    }

    @ViewBuilder private func caption(_ state: SpeechModel.State?, size: String, voices: Int) -> some View {
        switch state {
        case .downloading(let progress):
            detail("\(megabytes(progress?.received ?? 0)) of \(size)").monospacedDigit()
        case .opening:
            detail("Opening the voices")
        case .failed(let message), .damaged(let message):
            Text(message).font(.caption).foregroundStyle(.red)
        case .noModel, .ready, nil:
            detail("\(voices) voices, \(size)")
        }
    }

    private func detail(_ text: String) -> some View { Text(text).font(.caption).foregroundStyle(.secondary) }

    @ViewBuilder private func mark(_ state: SpeechModel.State?, isDownloaded: Bool) -> some View {
        switch state {
        case .ready: Image(systemName: "checkmark").fontWeight(.semibold)
        case .opening: ProgressView()
        case .downloading: EmptyView()
        case .failed: action("Retry")
        case .noModel, .damaged, nil: if !isDownloaded { action("Download") }
        }
    }

    private func action(_ title: String) -> some View { Text(title).font(.subheadline.weight(.medium)) }

    private func megabytes(_ bytes: Int64) -> String {
        "\((Double(bytes) / 1_000_000).formatted(.number.precision(.fractionLength(0)))) MB"
    }
}

private struct ErrorLabel: View {
    let message: String

    init(_ message: String) { self.message = message }

    var body: some View {
        Label(message, systemImage: "exclamationmark.triangle").foregroundStyle(.red)
    }
}

private struct Timing: View {
    let result: SpeechResult

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("\(result.audio / result.computing, format: .number.precision(.fractionLength(0)))×")
                .font(.system(.largeTitle, weight: .bold))
            Group {
                Text("faster than real time on the CPU")
                Text("\(seconds) s of speech in \(milliseconds(result.computing)) ms")
                Text("First sound after \(milliseconds(result.firstAudio)) ms")
            }
            .font(.caption)
            .foregroundStyle(.secondary)
        }
        .padding(.vertical, 4)
    }

    private var seconds: String { (result.audio / .seconds(1)).formatted(.number.precision(.fractionLength(1))) }

    private func milliseconds(_ duration: Duration) -> Int { Int(duration / .milliseconds(1)) }
}

private struct LicencesView: View {
    @Environment(\.dismiss) private var dismiss

    /// In parts, because the text is too long to lay out at once.
    private let paragraphs = BokbokTTS.licences.components(separatedBy: "\n\n")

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
