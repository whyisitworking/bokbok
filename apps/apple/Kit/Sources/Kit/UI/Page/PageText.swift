import SwiftUI

/// The text of the page, or what stands in its place when it is empty.
public struct PageText: View {
    @Environment(\.dynamicTypeSize) private var typeSize
    let parts: Parts
    @ObservedObject var shell: Shell
    public init(_ parts: Parts, _ shell: Shell) {
        self.parts = parts
        self.shell = shell
    }

    public var body: some View {
        Watch(parts.page.state) { page in
            VStack(spacing: 0) {
                text(page).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                if page.asksForText {
                    // The notice stands above the buttons, so it is drawn here and not by PageNotice.
                    VStack(spacing: Space.l) {
                        NoticeOfPage(parts: parts)
                        // On the Mac the sidebar opens files and the keyboard pastes.
                        #if !os(macOS)
                        buttons
                        #endif
                    }
                }
            }
        }
    }

    private func text(_ page: PageState) -> some View {
        ZStack(alignment: .top) {
            // It stays while a file is read: a new text view would ask for the keyboard again.
            Watch(parts.player.state) { player in
                Watch(parts.player.sentences) { sentences in
                    SpokenText(content: content(page, player, sentences), actions: actions)
                }
            }
            .opacity(page.opening == nil ? 1 : 0)
            .disabled(page.opening != nil)
            .accessibilityHidden(page.opening != nil)
            if let name = page.opening {
                Text(Words.opening(name)).letters(.headlineSmall).foregroundColor(.faint)
                    .pageColumn()
                    .padding(.top, Space.s)
            }
        }
    }

    private func content(_ page: PageState, _ player: PlayerState, _ sentences: [Range<Int>]) -> SpokenContent {
        var content = SpokenContent(
            text: page.text, version: page.version, cursor: page.cursor, isEditing: page.isEditing,
            isLocked: player.isLocked, sentences: sentences, asked: shell.asked, focus: shell.focus,
            growth: Letters.growth(typeSize), hasTitle: page.beginsWithTitle, hint: Words.emptyHint)
        // While the text can be typed in, nothing of it is coloured or followed.
        if page.isEditing { return content }
        let sentence = sentences.indices.contains(player.sentence) ? sentences[player.sentence] : nil
        let isWaiting = player.phase == .paused || (page.item?.isBook == true && player.phase == .ready)
        content.spokenUntil = player.spokenUntil
        // The word while it is heard, else the whole sentence that is next.
        content.marked = player.phase.isRunning ? player.word : isWaiting ? sentence : nil
        content.place = (player.phase.isRunning ? player.word?.lowerBound : nil) ?? sentence?.lowerBound
        return content
    }

    private var actions: SpokenActions {
        SpokenActions(
            typed: { parts.page.typed($0, cursor: $1) },
            jump: { sentence in
                shell.asked += 1
                parts.player.jump(to: sentence)
            })
    }

    #if !os(macOS)
    private var buttons: some View {
        HStack(spacing: Space.s) {
            SoftButton(Words.paste, icon: .contentPaste, action: paste)
            SoftButton(Words.openFile, icon: .folderOpen) { shell.openFile() }
        }
        .pageColumn()
    }

    /// The clipboard is read only now, after the tap.
    private func paste() {
        let text = UIPasteboard.general.string
        if let text { parts.page.openText(text, playsAtOnce: false) }
    }
    #endif
}

extension PageState {
    /// The page is empty and waits for a text: Paste and Open are there.
    var asksForText: Bool { isEditing && text.isEmpty && opening == nil }
    /// A book's chapter that begins with its title as a line of its own.
    var beginsWithTitle: Bool {
        guard let item, item.isBook, chapters.indices.contains(item.chapter) else { return false }
        let title = chapters[item.chapter].title
        return !title.isEmpty && text.hasPrefix(title + "\n")
    }
}

extension View {
    /// The edges of everything on the page: as the text's. On the Mac it begins at the left and is as wide as the window.
    func pageColumn() -> some View {
        #if os(macOS)
        frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, Space.edge)
        #else
        frame(maxWidth: Size.content, alignment: .leading).padding(.horizontal, Space.edge).frame(maxWidth: .infinity)
        #endif
    }
}
