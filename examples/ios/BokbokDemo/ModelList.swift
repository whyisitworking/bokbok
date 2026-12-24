import Bokbok
import SwiftUI

/// The models there are. The chosen one shows in its own row how far it is.
struct ModelList: View {
    @ObservedObject var model: SpeechModel

    private let models: [(model: BokbokModel, name: String)] = [
        (.pico, "KittenTTS pico"),
        (.nano, "KittenTTS nano"),
        (.mini, "KittenTTS mini"),
        (.kokoro, "Kokoro"),
    ]

    var body: some View {
        Section("Model") {
            ForEach(models, id: \.model) { row($0.model, $0.name) }
            if case .noModel = model.state {
                Text("Choosing a model downloads it once, from Hugging Face. After that, it works offline.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func row(_ choice: BokbokModel, _ name: String) -> some View {
        let isChosen = choice == model.model
        let state = isChosen ? model.state : nil
        return VStack(spacing: 8) {
            HStack {
                // After an error, this tries again.
                Button { model.choose(choice) } label: {
                    HStack {
                        VStack(alignment: .leading) {
                            Text(name).fontWeight(isChosen ? .semibold : .regular)
                            caption(state, size: megabytes(choice.downloadSize), voices: choice.voices.count)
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
