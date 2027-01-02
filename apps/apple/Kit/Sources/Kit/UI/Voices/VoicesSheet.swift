import SwiftUI

struct VoicesSheet: View {
    let parts: Parts
    let shell: Shell
    @ObservedObject private var page: Live<PageState>
    @ObservedObject private var shelf: Live<[Voice]>
    @ObservedObject private var downloads: Live<[Download: DownloadState]>
    @ObservedObject private var playing: Live<String?>
    @State private var engine: EngineName
    @State private var kitten: Model
    @State private var chatterbox: Model
    @State private var british: Bool
    /// The key of a voice that was tapped while its model is not there.
    @State private var tapped: String?

    init(parts: Parts, shell: Shell) {
        (self.parts, self.shell) = (parts, shell)
        (page, shelf) = (parts.page.state, parts.shelf.voices)
        (downloads, playing) = (parts.downloads.states, parts.previews.playing)
        let chosen = parts.page.state.value.voice
        _engine = State(initialValue: chosen.model.engine)
        _kitten = State(initialValue: chosen.model.engine == .kitten ? chosen.model : .pico)
        _chatterbox = State(initialValue: chosen.model.engine == .chatterbox ? chosen.model : .chatterbox)
        _british = State(initialValue: chosen.isBritish)
    }

    var body: some View {
        SheetFrame(Words.voice, gap: Space.s, onClose: { parts.page.show(nil) }) {
            VStack(alignment: .leading, spacing: Space.s) {
                Tabs(EngineName.allCases, chosen: engine, title: { $0.rawValue }) { engine = $0 }
                if engine == .chatterbox && !parts.hasChatterbox {
                    Text(Words.tooOld).letters(.bodyLarge).fixedSize(horizontal: false, vertical: true)
                } else {
                    models
                }
            }
        }
        .onDisappear { parts.previews.stop() }
    }

    private var model: Model {
        switch engine {
        case .kitten: kitten
        case .kokoro: .kokoro
        case .chatterbox: chatterbox
        }
    }

    @ViewBuilder private var models: some View {
        let model = model
        let mixes = shelf.value.filter { $0.model == model && !$0.isOwn }
        let voices = (ownVoices(model, shelf: shelf.value) + builtInVoices(model) + mixes).filter { model != .kokoro || $0.isBritish == british }
        let marked = voices.first { $0.key == tapped } ?? voices.first { $0.key == page.value.voice.key }
            ?? voices.first { $0.name == page.value.voice.name } ?? voices.first
        let isHere = model.download.map { downloads.value[$0] == .ready } ?? true

        Text(Words.line(model)).letters(.bodyMedium).foregroundColor(.faint).fixedSize(horizontal: false, vertical: true)
        if engine == .kitten {
            Tabs([Model.pico, .nano, .mini], chosen: kitten, title: { $0.size }) { kitten = $0 }
        }
        if engine == .chatterbox {
            Tabs([Model.chatterbox, .turbo], chosen: chatterbox, title: { $0.size }) { chatterbox = $0 }
        }
        if engine == .kokoro {
            Tabs([false, true], chosen: british, title: { $0 ? Words.british : Words.american }) { british = $0 }
        }
        list(voices, marked: marked, isHere: isHere)
        // With Chatterbox its room stays, so that nothing moves between Nano and Turbo.
        if let download = model.download, !isHere || engine == .chatterbox {
            MainButton(Words.get(engine == .chatterbox ? model.title : model.size, megabytes(parts.downloads.size(download))), icon: .download) {
                // Closed first: `get` may put the question about mobile data in its place.
                parts.page.show(nil)
                parts.page.get([download], voice: marked)
            }
            .disabled(isHere || isComing(download))
            .opacity(isHere ? 0 : 1)
            .accessibilityHidden(isHere)
        } else if model.canMix {
            SoftButton(Words.mixTwoVoices) {
                parts.previews.stop()
                parts.page.show(.mix(model))
            }
        }
    }

    private func isComing(_ download: Download) -> Bool {
        switch downloads.value[download] {
        case .waitingForWifi, .waiting, .running: true
        default: false
        }
    }

    /// Scrolls by itself, so that the title and the button stay.
    private func list(_ voices: [Voice], marked: Voice?, isHere: Bool) -> some View {
        ScrollViewReader { scroll in
            ScrollView {
                VStack(spacing: 0) {
                    ForEach(voices, id: \.key) { voice in
                        row(voice, isMarked: voice.key == marked?.key, isHere: isHere).id(voice.key)
                    }
                    if engine == .chatterbox { addOwn }
                }
            }
            #if os(macOS)
            // With "always show scroll bars" the bar would lie over the Play buttons.
            .scrollIndicators(.never)
            #endif
            .onAppear { if let marked { scroll.scrollTo(marked.key, anchor: .center) } }
        }
        .frame(maxHeight: Size.row * (1 + 1 + 1 + 1))
        // As high as its rows, up to four of them.
        .fixedSize(horizontal: false, vertical: true)
        // Another list starts at its own top.
        .id("\(model.rawValue) \(british)")
    }

    @ViewBuilder private func row(_ voice: Voice, isMarked: Bool, isHere: Bool) -> some View {
        let line = voice.isOwn ? Words.yourOwnVoice : nil
        let choose = { if isHere { parts.page.choose(voice) } else { tapped = voice.key } }
        // The tick as a symbol also tells a screen reader that the row is selected.
        if isMarked {
            ListRow(voice.label, line: line, lead: .check, action: choose) { hearButton(voice, isHere: isHere) }
        } else {
            ListRow(title: voice.label, line: line, leadView: Color.clear.frame(width: Size.icon, height: Size.icon), action: choose) {
                hearButton(voice, isHere: isHere)
            }
        }
    }

    private func hearButton(_ voice: Voice, isHere: Bool) -> some View {
        let isHeard = playing.value == voice.key
        return IconButton(isHeard ? .stop : .playArrow, isHeard ? Words.stopHearing : Words.hear(voice.label), edge: .trailing) {
            if isHeard {
                parts.previews.stop()
            } else {
                parts.previews.hear(voice, options: parts.preferences.choices.value.options)
            }
        }
        // Only a built-in voice has a sample in the app.
        .disabled(!isHere && (voice.isOwn || voice.isMix))
    }

    private var addOwn: some View {
        ListRow(Words.addOwnVoice, lead: .add, action: {
            parts.page.show(nil)
            parts.own.preferred = model
            shell.open(.ownVoice)
        }) {
            Symbol.mic.image().allowsHitTesting(false)
        }
    }
}
