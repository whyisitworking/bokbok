import SwiftUI

struct RecentScreen: View {
    let parts: Parts
    let shell: Shell

    var body: some View {
        VStack(spacing: 0) {
            PageHeader(Words.recent, onBack: shell.back) {
                Watch(parts.player.state) { player in
                    IconButton(.add, Words.newText, edge: .trailing) {
                        parts.page.newText()
                        shell.home()
                    }
                    .disabled(player.isLocked)
                }
            }
            RecentList(parts, style: .page, onOpened: shell.home)
        }
        .frame(maxWidth: Size.content)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .foregroundColor(.ink)
        .background(Color.surface)
    }
}

/// The rows, newest first, with the notice for undoing above them. Also the Mac's sidebar.
public struct RecentList: View {
    /// On the Mac: rows of 64 with a corner of 12, the open one in primaryContainer.
    public enum Style { case page, sidebar }

    private let parts: Parts
    private let style: Style
    private let onOpened: () -> Void
    @State private var removed: Item?
    #if DEBUG
    /// So that the board can show the notice for undoing.
    static var boardRemoved: (parts: Parts, item: Item)?
    #endif

    public init(_ parts: Parts, style: Style, onOpened: @escaping () -> Void = {}) {
        (self.parts, self.style, self.onOpened) = (parts, style, onOpened)
        #if DEBUG
        if let shown = Self.boardRemoved, shown.parts === parts { _removed = State(initialValue: shown.item) }
        #endif
    }

    public var body: some View {
        Watch(parts.library.recent) { items in
            Watch(parts.page.state) { page in
                Watch(parts.player.state) { player in
                    VStack(spacing: 0) {
                        if items.isEmpty { nothing } else { rows(items, open: page.item?.id, player: player) }
                        if let removed { undo(removed) }
                    }
                }
            }
        }
    }

    private func rows(_ items: [Item], open: ItemID?, player: PlayerState) -> some View {
        ScrollView {
            LazyVStack(spacing: style == .page ? 0 : Space.xs) {
                ForEach(items) { item in
                    row(item, isOpen: item.id == open, player: player)
                }
            }
            .padding(.horizontal, style == .page ? Space.edge : Space.s)
            .padding(.top, style == .page ? Space.s : 0)
            .padding(.bottom, style == .page ? Space.xl : Space.s)
        }
        .frame(maxHeight: .infinity)
    }

    @ViewBuilder private func row(_ item: Item, isOpen: Bool, player: PlayerState) -> some View {
        // While a file is saved, the page cannot change.
        let canOpen = !player.isLocked || isOpen
        let canRemove = !(player.isLocked && isOpen)
        let open = {
            parts.page.open(item.id)
            onOpened()
        }
        switch style {
        case .page:
            let isPlaying = isOpen && player.phase.isRunning
            ListRow(
                item.title, line: line(item, isPlaying: isPlaying),
                lead: isPlaying ? .graphicEq : item.isBook ? .toc : .notes, action: open
            ) {
                IconButton(.delete, Words.remove(item.title), edge: .trailing) { remove(item) }.disabled(!canRemove)
            }
            .disabled(!canOpen)
        case .sidebar:
            let chapters = item.isBook ? Words.chapter(item.chapter + 1, of: parts.library.chapters(item.id).count) : nil
            SidebarRow(
                title: item.title, line: chapters ?? line(item, isPlaying: false), symbol: item.isBook ? .menuBook : .notes,
                isOpen: isOpen, canRemove: canRemove, open: open, remove: { remove(item) }
            )
            .disabled(!canOpen)
        }
    }

    /// "Today, 8 seconds", "3 January, chapter 2", "Playing, chapter 1".
    private func line(_ item: Item, isPlaying: Bool) -> String {
        let what = item.isBook ? Words.recentChapter(item.chapter + 1) : Words.length(item.seconds)
        if isPlaying { return Words.recentPlaying(what) }
        let day = switch daysAgo(item.usedAt, now: Date()) {
        case 0: Words.today
        case 1: Words.yesterday
        default: dayAndMonth.string(from: item.usedAt)
        }
        return "\(day), \(what)"
    }

    private var nothing: some View {
        GeometryReader { place in
            ScrollView {
                VStack(alignment: .leading, spacing: Space.l) {
                    Text(Words.recentEmpty).letters(style == .page ? .titleLarge : .bodyLarge)
                    Text(Words.recentEmptyLine).letters(.bodyMedium).foregroundColor(.faint)
                }
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, style == .page ? Space.edge : Space.l)
                .frame(maxWidth: .infinity, minHeight: place.size.height, alignment: .leading)
            }
        }
    }

    private func undo(_ item: Item) -> some View {
        NoticeCard(Words.removed(item.title)) {
            LinkButton(Words.undo) {
                parts.library.restore(item.id)
                removed = nil
            }
        }
        // The sidebar has the colour of the card.
        .overlay {
            if style == .sidebar {
                RoundedRectangle(cornerRadius: Corner.notice).strokeBorder(Color.rowLine, lineWidth: Size.line)
                    .allowsHitTesting(false)
            }
        }
        .padding(.horizontal, style == .page ? Space.edge : Space.s)
        .padding(.bottom, style == .page ? Space.xl : Space.s)
    }

    private func remove(_ item: Item) {
        if item.id == parts.page.state.value.item?.id, parts.player.state.value.phase.isRunning { parts.player.pause(nil) }
        parts.page.remove(item.id)
        // The page keeps an item that it is saving.
        if parts.library.find(item.id)?.isRemoved == true { removed = item }
    }
}

private struct SidebarRow: View {
    let title: String
    let line: String
    let symbol: Symbol
    let isOpen: Bool
    let canRemove: Bool
    let open: () -> Void
    let remove: () -> Void
    @State private var isUnderPointer = false
    @FocusState private var hasFocus: Bool

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: Corner.notice)
        let showsRemove = isUnderPointer || hasFocus
        Button(action: open) {
            HStack(spacing: Space.m) {
                symbol.image()
                VStack(alignment: .leading, spacing: 0) {
                    Text(title).letters(.bodyLarge).lineLimit(1)
                    Text(line).letters(.bodyMedium).lineLimit(1).foregroundColor(isOpen ? .onPale : .faint)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.leading, Space.m)
            // Room for the remove button, so that it covers no words.
            .padding(.trailing, showsRemove ? Size.target : Space.m)
            .frame(minHeight: Size.sidebarRow)
            .foregroundColor(isOpen ? .onPale : .ink)
            .background(isOpen ? Color.pale : .clear, in: shape)
            .contentShape(shape)
        }
        .partButton(shape)
        .accessibilityAddTraits(isOpen ? .isSelected : [])
        // A screen reader does not find a button that is not seen.
        .accessibilityAction(named: Words.remove(title)) { if canRemove { remove() } }
        .overlay(alignment: .trailing) {
            IconButton(.delete, Words.remove(title), action: remove)
                .disabled(!canRemove)
                .opacity(showsRemove ? 1 : 0)
        }
        .focused($hasFocus)
        .onHover { isUnderPointer = $0 }
        .contextMenu { Button(Words.remove(title), action: remove).disabled(!canRemove) }
    }
}

private let dayAndMonth: DateFormatter = {
    let formatter = DateFormatter()
    // The app's words are English, whatever the device is set to.
    formatter.locale = Locale(identifier: "en_US_POSIX")
    formatter.dateFormat = "d MMMM"
    return formatter
}()

/// Days of the calendar between two moments: 1 for yesterday evening, also shortly after midnight.
nonisolated func daysAgo(_ date: Date, now: Date, calendar: Calendar = .current) -> Int {
    // Rounded: a day on which the clocks change has 23 or 25 hours.
    let seconds = calendar.startOfDay(for: now).timeIntervalSince(calendar.startOfDay(for: date))
    return Int((seconds / 86_400).rounded())
}
