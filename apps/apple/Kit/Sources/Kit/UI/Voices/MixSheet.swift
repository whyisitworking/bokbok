import SwiftUI

struct MixSheet: View {
    let model: Model
    let parts: Parts
    @ObservedObject private var playing: Live<String?>
    @State private var first = 0
    @State private var second = 1
    /// The part of the second voice, 10 to 90.
    @State private var share = 50.0
    /// Nil until the person writes a name of their own.
    @State private var typed: String?

    init(model: Model, parts: Parts) {
        (self.model, self.parts) = (model, parts)
        playing = parts.previews.playing
    }

    var body: some View {
        let voices = builtInVoices(model)
        let one = voices[first], two = voices[second]
        let name = typed ?? Words.mixName(one.label, two.label)
        let mix = Voice(model, mixName(one, two, share: Int(share)), name.trimmingCharacters(in: .whitespaces))
        let isHeard = playing.value == mix.key

        SheetFrame(Words.mixTwoVoices, onClose: { parts.page.show(nil) }) {
            HStack(spacing: Space.s) {
                picker(Words.firstVoice, voices, $first)
                Spacer(minLength: 0)
                picker(Words.secondVoice, voices, $second)
            }
            ValueSlider(Words.share(of: two.label), value: $share, in: 10...90, step: 10, spoken: Words.percent(Int(share)))
            HStack(spacing: Space.s) {
                Text(Words.percent(100 - Int(share))).letters(.bodyLarge)
                Spacer(minLength: 0)
                IconButton(isHeard ? .stop : .playArrow, isHeard ? Words.stopHearing : Words.hearMix) {
                    if isHeard {
                        parts.previews.stop()
                    } else {
                        parts.previews.hear(mix, options: parts.preferences.choices.value.options)
                    }
                }
                .disabled(first == second)
                Spacer(minLength: 0)
                Text(Words.percent(Int(share))).letters(.bodyLarge)
            }
            NameField(Words.name, text: Binding(get: { name }, set: { typed = $0 }))
            MainButton(Words.useThisVoice) {
                do {
                    // The same mix again takes the new name, and is not listed twice.
                    for old in parts.shelf.voices.value where old.key == mix.key { try parts.shelf.delete(old) }
                    try parts.shelf.add(mix)
                } catch {
                    // A full device keeps the sheet open: a voice that is not stored must not be chosen.
                    return
                }
                parts.page.choose(mix)
            }
            .disabled(first == second || mix.label.isEmpty)
        }
        .onDisappear { parts.previews.stop() }
    }

    /// Looks like a ``SmallButton`` and opens the system's menu.
    private func picker(_ which: String, _ voices: [Voice], _ chosen: Binding<Int>) -> some View {
        Menu {
            ForEach(voices.indices, id: \.self) { index in
                Button(voices[index].label) { chosen.wrappedValue = index }
            }
        } label: {
            Text(voices[chosen.wrappedValue].label).letters(.labelLarge).lineLimit(1)
                .foregroundColor(.ink)
                .padding(.horizontal, Space.l)
                .padding(.vertical, Space.s)
                .frame(minWidth: Size.target, minHeight: Size.smallButton)
                .background(Color.container, in: Capsule())
                .padding(.vertical, Space.xs)
                .contentShape(Rectangle())
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .accessibilityLabel(which)
        .accessibilityValue(voices[chosen.wrappedValue].label)
    }
}
