import Kit
import SwiftUI

/// The sidebar, the page, and the popovers over both.
struct MainView: View {
    let parts: Parts
    @ObservedObject var shell: Shell
    @ObservedObject var inSettings: Live<Bool>

    var body: some View {
        Watch(parts.page.state) { page in
            let popover = inSettings.value ? nil : page.sheet
            HStack(spacing: 0) {
                Sidebar(parts: parts, shell: shell)
                VStack(spacing: 0) {
                    if shell.path.contains(.ownVoice) {
                        RouteView(.ownVoice, parts, shell)
                    } else {
                        header(page)
                        PageText(parts, shell)
                        PageNotice(parts)
                        PlayerBlock(parts, shell)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color.surface)
            }
            .accessibilityHidden(popover != nil)
            .overlay { Popovers(sheet: popover, parts: parts, shell: shell) }
        }
    }

    private func header(_ page: PageState) -> some View {
        HStack(spacing: Space.xs) {
            Text(page.item?.title ?? Words.newText).letters(.titleMedium).lineLimit(1)
                .accessibilityAddTraits(.isHeader)
                .frame(maxWidth: .infinity, alignment: .leading)
            if page.item?.isBook == true {
                Watch(parts.player.state) { player in
                    IconButton(.toc, Words.chapters, edge: .trailing) { parts.page.show(.chapters) }
                        .disabled(player.isLocked)
                }
            }
        }
        .padding(.horizontal, Space.edge)
        .frame(height: Size.topBar)
        .foregroundColor(.ink)
    }
}

private struct Sidebar: View {
    let parts: Parts
    let shell: Shell

    var body: some View {
        VStack(spacing: 0) {
            // The traffic lights are at the left of this row.
            HStack(spacing: 0) {
                Spacer(minLength: 0)
                IconButton(.folderOpen, Words.openAFile) { shell.openFile() }
                Watch(parts.player.state) { player in
                    IconButton(.add, Words.newText) {
                        shell.home()
                        parts.page.newText()
                        shell.focus += 1
                    }
                    .disabled(player.isLocked)
                }
            }
            .padding(.trailing, Space.s)
            .frame(height: Size.topBar)
            RecentList(parts, style: .sidebar, onOpened: shell.home)
            IconButton(.settings, Words.settings) { shell.showSettings(.settings) }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding([.horizontal, .bottom], Space.s)
        }
        .frame(width: Size.sidebar)
        .foregroundColor(.ink)
        .background(Color.container)
    }
}

/// The popover of a window, if it has one. It comes and goes a turn later than the sheet: SwiftUI loses the next click
/// if a button takes its own view away at once.
struct Popovers: View {
    let sheet: Sheet?
    let parts: Parts
    let shell: Shell
    @State private var shown: Sheet?

    var body: some View {
        ZStack {
            if let shown { Popover(sheet: shown, parts: parts, shell: shell) }
        }
        .onAppear { shown = sheet }
        .onChange(of: sheet) { new in DispatchQueue.main.async { shown = new } }
    }
}

/// A sheet, drawn inside the window: the system's popover cannot have these corners.
private struct Popover: View {
    let sheet: Sheet
    let parts: Parts
    let shell: Shell
    /// From the window's bottom, above the player's buttons.
    private let above = Size.topBar + Space.xl

    var body: some View {
        // The voices open at their button, all else at the right.
        let isAtText =
            switch sheet {
            case .voices, .mix: true
            default: false
            }
        GeometryReader { window in
            ZStack(alignment: isAtText ? .bottomLeading : .bottomTrailing) {
                // A click outside closes, and does nothing else.
                // A button, as it also takes the click that brings the window forward.
                Button(action: closeByClick) { Color.clear.contentShape(Rectangle()) }
                    .buttonStyle(.plain)
                    .accessibilityHidden(true)
                card
                    .frame(maxHeight: max(window.size.height - above - Size.topBar, 0), alignment: .bottom)
                    .padding(.bottom, above)
                    .padding(.leading, isAtText ? Size.sidebar + Space.edge : 0)
                    .padding(.trailing, isAtText ? 0 : Space.edge)
            }
        }
    }

    private var card: some View {
        let shape = RoundedRectangle(cornerRadius: Corner.sheet)
        return SheetView(sheet, parts, shell)
            .frame(width: Size.popover)
            .clipShape(shape)
            .background(shape.fill(Color.sheet).shadow(color: .scrim, radius: Space.m, y: Space.s))
            .overlay(shape.strokeBorder(Color.rowLine, lineWidth: Size.line).allowsHitTesting(false))
            .accessibilityAddTraits(.isModal)
    }

    /// Not while a file is saved, as the cross is dimmed then.
    private func closeByClick() {
        if sheet == .save, case .making = parts.saver.state.value { return }
        parts.previews.stop()
        parts.page.show(nil)
    }
}
