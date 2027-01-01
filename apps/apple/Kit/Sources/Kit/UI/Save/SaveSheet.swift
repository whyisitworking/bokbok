import SwiftUI

struct SaveSheet: View {
    let parts: Parts
    let shell: Shell
    /// Nil until the person types one: then the suggested one is shown.
    @State private var typed: String?

    #if os(macOS)
    // The previews of a Mac do not notice headphones. One for all sheets: CoreAudio keeps a pointer to it.
    private static let headphones = DeviceRights()
    #endif

    var body: some View {
        Watch(parts.saver.state) { state in
            let isMaking = if case .making = state { true } else { false }
            SheetFrame(title(state), canClose: !isMaking, onClose: { parts.page.show(nil) }) {
                // The cross keeps its place while it cannot be used.
                if isMaking { IconButton(.close, Words.close, edge: .trailing) {}.disabled(true) }
            } content: {
                switch state {
                case .none: choice
                case .making(let made, let total): progress(made, total)
                case .done(let files, let m4a, let seconds): saved(files, m4a: m4a, seconds: seconds)
                case .full(let made, let total):
                    message(Words.notSavedFull(Int(made / 60), of: wholeMinutes(total)))
                    MainButton(Words.freeUpSpace) {
                        parts.page.show(nil)
                        shell.open(.downloads)
                    }
                    SoftButton(Words.tryAgain, icon: .refresh, action: save)
                case .failed:
                    message(Words.notSavedFailed)
                    MainButton(Words.tryAgain, icon: .refresh, action: save)
                }
            }
        }
        .onDisappear {
            stopHearing()
            parts.saver.dismiss()
        }
    }

    // MARK: - The choice

    private var choice: some View {
        Watch(parts.preferences.choices) { choices in
            NameField(Words.name, text: Binding(get: { name }, set: { typed = $0 }))
            Tabs([true, false], chosen: choices.m4a, title: { $0 ? Words.m4a : Words.wav }) { m4a in
                parts.preferences.change { $0.m4a = m4a }
            }
            SwitchRow(
                Words.captions, line: Words.captionsLine, lead: .closedCaption,
                isOn: Binding(get: { choices.captions }, set: { on in parts.preferences.change { $0.captions = on } }))
            Watch(parts.player.state) { player in
                MainButton(
                    book == nil ? Words.save : Words.save(Words.length(max(Int(player.total), 1))), icon: .download,
                    action: save)
            }
        }
    }

    /// The open book and its chapter, from 1. Nil for a text.
    private var book: (title: String, chapter: Int)? {
        guard let item = parts.page.state.value.item, item.isBook else { return nil }
        return (item.title, item.chapter + 1)
    }

    private var name: String {
        if let typed { return typed }
        if let book { return Words.saveChapterName(book.title, book.chapter) }
        return suggestedName(parts.page.state.value.text)
    }

    private func title(_ state: SaveState) -> String {
        switch state {
        case .none: book.map { Words.saveChapter($0.chapter) } ?? Words.saveAudio
        case .making: Words.saving
        case .done: Words.saved
        case .full, .failed: Words.notSaved
        }
    }

    private func save() {
        let choices = parts.preferences.choices.value
        let request = SaveRequest(name: name, m4a: choices.m4a, captions: choices.captions)
        let asked = parts.page.state.value
        Task {
            guard let place = await shell.savePlace(request) else { return }
            // The Mac's dialog lets a text come in from outside: it must not be saved under this name.
            let page = parts.page.state.value
            guard page.version == asked.version, page.text == asked.text else { return }
            parts.previews.stop()
            parts.saver.start(request, text: parts.page.state.value.text, to: place)
            // The Mac's dialog may have closed the popover, and the progress has to be seen.
            parts.page.show(.save)
        }
    }

    // MARK: - While and after

    @ViewBuilder private func progress(_ made: Double, _ total: Double) -> some View {
        ProgressLine(total > 0 ? made / total : 0)
        HStack(spacing: Space.m) {
            Text(total < 120 ? Words.savingShort : Words.saving(Int(made / 60), of: wholeMinutes(total)))
                .letters(.bodyMedium).foregroundColor(.faint)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            LinkButton(Words.cancel) { parts.saver.cancel() }
        }
    }

    @ViewBuilder private func saved(_ files: SavedFiles, m4a: Bool, seconds: Double) -> some View {
        Text(Words.savedWhere(files.audio.deletingLastPathComponent().lastPathComponent))
            .letters(.bodyMedium).foregroundColor(.faint).fixedSize(horizontal: false, vertical: true)
        VStack(spacing: 0) {
            ListRow(files.name, line: Words.savedFile(m4a: m4a, Words.length(Int(seconds.rounded()))), lead: .audioFile, end: {
                Watch(parts.previews.playing) { playing in
                    let isHeard = playing == files.audio.path
                    IconButton(isHeard ? .stop : .playArrow, isHeard ? Words.stop : Words.playAudio, edge: .trailing) {
                        if isHeard { stopHearing() } else { hear(files.audio) }
                    }
                }
            })
            if files.captions != nil {
                ListRow(Words.captions, line: Words.srt, lead: .closedCaption)
            }
        }
        // The player may be started from outside the sheet, by a key or the lock screen.
        Watch(parts.player.state) { player in
            ShareButton(files: [files.audio] + [files.captions].compactMap { $0 })
                .onChange(of: player.phase.isRunning) { isRunning in
                    if isRunning { stopHearing() }
                }
        }
    }

    private func message(_ text: String) -> some View {
        Text(text).letters(.bodyLarge).fixedSize(horizontal: false, vertical: true)
    }

    private func wholeMinutes(_ seconds: Double) -> Int { Int((seconds / 60).rounded()) }

    private func hear(_ audio: URL) {
        parts.previews.hear(key: audio.path, file: audio)
        #if os(macOS)
        Self.headphones.onLost = { [previews = parts.previews] _ in previews.stop() }
        _ = Self.headphones.take()
        #endif
    }

    /// Only what this sheet plays: a voice that is being heard elsewhere goes on.
    private func stopHearing() {
        #if os(macOS)
        Self.headphones.giveBack()
        #endif
        if case .done(let files, _, _) = parts.saver.state.value, parts.previews.playing.value == files.audio.path {
            parts.previews.stop()
        }
    }
}

/// Looks like a ``MainButton``. Only the system's own link opens its sheet for sharing at the right place.
private struct ShareButton: View {
    let files: [URL]

    var body: some View {
        ShareLink(items: files) {
            HStack(spacing: Space.s) {
                Symbol.share.image()
                Text(Words.share).letters(.titleMedium)
            }
            .padding(.vertical, Space.s)
            .frame(maxWidth: .infinity, minHeight: Size.button)
            .fixedSize(horizontal: false, vertical: true)
            .foregroundColor(.onStrong)
            .background(Color.strong, in: Capsule())
            .contentShape(Capsule())
        }
        .partButton(Capsule())
    }
}
