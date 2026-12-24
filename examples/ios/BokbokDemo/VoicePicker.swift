import Bokbok
import SwiftUI

/// "Heart" for Kokoro's af_heart: the group says what the letters in front mean.
func voiceTitle(_ name: String) -> String { (name.split(separator: "_").last ?? "").capitalized }

/// All voices of a model at a glance. Choosing one closes the sheet.
struct VoicePicker: View {
    let voices: [BokbokVoice]
    @Binding var selection: String

    @Environment(\.dismiss) private var dismiss

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                Text("Voice").font(.title2.bold()).padding(.leading, 16).accessibilityAddTraits(.isHeader)
                ForEach(groups, id: \.title) { group in
                    VStack(alignment: .leading, spacing: 8) {
                        Text(group.title).font(.caption).foregroundStyle(.secondary).padding(.leading, 16)
                        LazyVGrid(columns: Array(repeating: GridItem(spacing: 8), count: 3), spacing: 8) {
                            ForEach(group.voices, id: \.name) { pill($0.name) }
                        }
                    }
                }
            }
            .padding(.horizontal, 20)
            .padding(.top, 32)
        }
        .background(Color(.systemGroupedBackground))
        .presentationDragIndicator(.visible)
        .presentationDetents(voices.count > 12 ? [.large] : [.medium, .large])
    }

    private func pill(_ name: String) -> some View {
        let isSelected = name == selection
        return Button {
            selection = name
            dismiss()
        } label: {
            Text(voiceTitle(name))
                .fontWeight(isSelected ? .semibold : .regular)
                .lineLimit(1)
                .minimumScaleFactor(0.7)
                .foregroundStyle(isSelected ? Color(.systemBackground) : .primary)
                .padding(.horizontal, 8)
                .frame(maxWidth: .infinity, minHeight: 48)
                .background(isSelected ? Color.primary : Color(.secondarySystemGroupedBackground), in: .capsule)
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    private var groups: [(title: String, voices: [BokbokVoice])] {
        var groups: [(title: String, voices: [BokbokVoice])] = []
        for voice in voices {
            let title = title(voice)
            if let index = groups.firstIndex(where: { $0.title == title }) {
                groups[index].voices.append(voice)
            } else {
                groups.append((title, [voice]))
            }
        }
        return groups
    }

    /// Only what the authors of the model say: KittenML names no accents.
    private func title(_ voice: BokbokVoice) -> String {
        let people = switch voice.gender {
        case .female: "women"
        case .male: "men"
        default: "voices"
        }
        return switch voice.accent {
        case .american: "American \(people)"
        case .british: "British \(people)"
        default: people.capitalized
        }
    }
}
