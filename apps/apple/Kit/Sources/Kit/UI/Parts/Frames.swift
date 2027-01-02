import SwiftUI

/// 64 high, titleLarge, `line` below the title in bodyMedium and onSurfaceVariant. On the Mac: without a way back, if `onBack` is nil.
public struct PageHeader<Actions: View>: View {
    @Environment(\.dynamicTypeSize) private var typeSize
    private let title: String
    private let line: String?
    private let onBack: (() -> Void)?
    private let actions: Actions

    public init(_ title: String, line: String? = nil, onBack: (() -> Void)? = nil, @ViewBuilder actions: () -> Actions) {
        (self.title, self.line, self.onBack, self.actions) = (title, line, onBack, actions())
    }

    public var body: some View {
        HStack(spacing: Space.xs) {
            if let onBack { IconButton(.arrowBack, Words.back, edge: .leading, action: onBack) }
            VStack(alignment: .leading, spacing: 0) {
                // With a second line the title is smaller, so that both fit the height. Large letters are never cut.
                Text(title).letters(line == nil ? .titleLarge : .titleMedium)
                    .lineLimit(typeSize.isAccessibilitySize ? nil : line == nil ? 1 + 1 : 1)
                    .accessibilityAddTraits(.isHeader)
                if let line { Text(line).letters(.bodyMedium).foregroundColor(.faint) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            HStack(spacing: 0) { actions }
        }
        .padding(.horizontal, Space.edge)
        // Large letters make it higher than its 64: they stay clear of the edges.
        .padding(.vertical, Space.xs)
        .frame(minHeight: Size.topBar)
        .fixedSize(horizontal: false, vertical: true)
        .foregroundColor(.ink)
    }
}

/// Header, then content that is at most 640 wide, in the middle, and scrolls if it has to. `bottom` stays below, above the keyboard.
/// In the Mac's settings window, whose pages have no way back, it stands at the left and may fill the board's window.
public struct Screen<Actions: View, Content: View, Bottom: View>: View {
    private let title: String
    private let onBack: (() -> Void)?
    private let actions: Actions
    private let content: Content
    private let bottom: Bottom

    public init(
        _ title: String, onBack: (() -> Void)?, @ViewBuilder actions: () -> Actions = { EmptyView() },
        @ViewBuilder content: () -> Content, @ViewBuilder bottom: () -> Bottom = { EmptyView() }
    ) {
        (self.title, self.onBack, self.actions) = (title, onBack, actions())
        (self.content, self.bottom) = (content(), bottom())
    }

    public var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                column { content }.padding(.top, Space.s).padding(.bottom, Space.xl)
            }
            .safeAreaInset(edge: .top, spacing: 0) {
                PageHeader(title, onBack: onBack) { actions }
                    .frame(maxWidth: width)
                    .frame(maxWidth: .infinity, alignment: side)
                    .background(Color.surface)
            }
            if Bottom.self != EmptyView.self {
                column { bottom }.padding(.bottom, Space.xl)
            }
        }
        .foregroundColor(.ink)
        .background(Color.surface)
    }

    private func column(@ViewBuilder _ parts: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: Space.l, content: parts)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, Space.edge)
            .frame(maxWidth: width)
            .frame(maxWidth: .infinity, alignment: side)
    }

    private var isSettingsWindow: Bool {
        #if os(macOS)
        onBack == nil
        #else
        false
        #endif
    }
    private var width: CGFloat { isSettingsWindow ? Size.window.width - Size.sidebar : Size.content }
    private var side: Alignment { isSettingsWindow ? .leading : .center }
}

/// What is inside a sheet or a popover: the title in titleLarge, `beside` and a cross in one row, then the parts with 16 between
/// them. They scroll if there is too little room. The corners and the ground belong to who shows it.
public struct SheetFrame<Beside: View, Content: View>: View {
    private let title: String
    private let gap: CGFloat
    private let canClose: Bool
    private let onClose: () -> Void
    private let beside: Beside
    private let content: Content

    public init(
        _ title: String, gap: CGFloat = Space.l, canClose: Bool = true, onClose: @escaping () -> Void,
        @ViewBuilder beside: () -> Beside = { EmptyView() }, @ViewBuilder content: () -> Content
    ) {
        (self.title, self.gap, self.canClose, self.onClose) = (title, gap, canClose, onClose)
        (self.beside, self.content) = (beside(), content())
    }

    public var body: some View {
        let parts = VStack(alignment: .leading, spacing: gap) { content }.frame(maxWidth: .infinity, alignment: .leading)
        VStack(spacing: gap) {
            HStack(spacing: Space.m) {
                Text(title).letters(.titleLarge).accessibilityAddTraits(.isHeader)
                    .frame(maxWidth: .infinity, alignment: .leading)
                beside
                if canClose {
                    IconButton(.close, Words.close, edge: .trailing, action: onClose).keyboardShortcut(.cancelAction)
                }
            }
            .frame(minHeight: Size.target)
            .fixedSize(horizontal: false, vertical: true)
            #if os(macOS)
            ViewThatFits(in: .vertical) {
                parts
                ScrollView { parts }
            }
            #else
            // Always in the scroll view: the keyboard makes the sheet smaller, and a view built anew loses it.
            ScrollView { parts }.scrollBounceBehavior(.basedOnSize)
            #endif
        }
        .padding(.top, Space.s)
        .padding([.horizontal, .bottom], Space.l)
        .foregroundColor(.ink)
    }
}

/// surfaceContainer, corner 12, 12 and 16 inside, bodyMedium. Announced once.
public struct NoticeCard<Action: View>: View {
    private let text: String
    private let fraction: Double?
    private let action: Action

    /// `fraction`: a ``ProgressLine`` below the words.
    public init(_ text: String, fraction: Double? = nil, @ViewBuilder action: () -> Action = { EmptyView() }) {
        (self.text, self.fraction, self.action) = (text, fraction, action())
    }

    public var body: some View {
        HStack(spacing: Space.m) {
            VStack(alignment: .leading, spacing: Space.s) {
                Text(text).letters(.bodyMedium).fixedSize(horizontal: false, vertical: true)
                if let fraction { ProgressLine(fraction) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            action
        }
        .padding(.horizontal, Space.l)
        .padding(.vertical, Space.m)
        .foregroundColor(.ink)
        .background(Color.container, in: RoundedRectangle(cornerRadius: Corner.notice))
        // A number that counts up is not said again at every step.
        .task(id: text.filter { !$0.isNumber }) { announce(text) }
    }

    private func announce(_ words: String) {
        if #available(iOS 17, macOS 14, *) {
            AccessibilityNotification.Announcement(words).post()
        } else {
            #if os(macOS)
            let app = NSApplication.shared
            NSAccessibility.post(
                element: app.mainWindow ?? app, notification: .announcementRequested,
                userInfo: [.announcement: words, .priority: NSAccessibilityPriorityLevel.high.rawValue])
            #else
            UIAccessibility.post(notification: .announcement, argument: words)
            #endif
        }
    }
}

/// 56 high, or 72 with a second line; a line of 1 above it in outlineVariant. The whole row is one button if `action` is given.
/// `end`: at the end of the row, on one edge in all rows.
public struct ListRow<End: View>: View {
    @Environment(\.isEnabled) private var isEnabled
    private let title: String
    private let line: String?
    private let leadView: AnyView?
    private let isTicked: Bool
    private let action: (() -> Void)?
    private let end: End

    public init(
        _ title: String, line: String? = nil, lead: Symbol? = nil, action: (() -> Void)? = nil,
        @ViewBuilder end: () -> End = { EmptyView() }
    ) {
        (self.title, self.line, self.action, self.end) = (title, line, action, end())
        leadView = lead.map { AnyView($0.image()) }
        isTicked = lead == .check
    }

    /// For a row that keeps the place of an icon empty, so that its words line up with the rows that have one.
    init(
        title: String, line: String? = nil, leadView: (some View)?, action: (() -> Void)? = nil,
        @ViewBuilder end: () -> End = { EmptyView() }
    ) {
        (self.title, self.line, self.action, self.end) = (title, line, action, end())
        self.leadView = leadView.map { AnyView($0) }
        isTicked = false
    }

    public var body: some View {
        RowLayout(isTall: line != nil) {
            // Taps on the icon and the words go through to the button behind the row.
            RowWords(title: title, line: line, lead: leadView)
                .opacity(isEnabled ? 1 : dimmed)
                .allowsHitTesting(action == nil)
                .accessibilityElement(children: .combine)
                .accessibilityHidden(action != nil)
            end
        }
        .background {
            if let action {
                Button(action: action) { Color.clear.contentShape(Rectangle()) }
                    .partButton(Rectangle())
                    .accessibilityLabel([title, line].compactMap { $0 }.joined(separator: ", "))
                    .accessibilityAddTraits(isTicked ? .isSelected : [])
                    .accessibilitySortPriority(1)
            }
        }
        .accessibilityElement(children: .contain)
    }
}

/// The measures of a row, and its line.
private struct RowLayout<Content: View>: View {
    let isTall: Bool
    @ViewBuilder let content: Content

    var body: some View {
        HStack(spacing: Space.m) { content }
            .padding(.vertical, isTall ? Space.s : Space.xs)
            // The line is part of the height.
            .padding(.top, Size.line)
            .frame(minHeight: isTall ? Size.tallRow : Size.row)
            // Else a crowded stack takes the row down to the smallest height, below what is in it.
            .fixedSize(horizontal: false, vertical: true)
            .foregroundColor(.ink)
            .overlay(alignment: .top) { Color.rowLine.frame(height: Size.line).allowsHitTesting(false) }
    }
}

private struct RowWords: View {
    let title: String
    let line: String?
    let lead: AnyView?

    var body: some View {
        HStack(spacing: Space.m) {
            if let lead { lead.padding(.trailing, Space.xs) }
            VStack(alignment: .leading, spacing: 0) {
                Text(title).letters(.bodyLarge)
                if let line { Text(line).letters(.bodyMedium).foregroundColor(.faint) }
            }
            .multilineTextAlignment(.leading)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

public struct SwitchRow: View {
    private let title: String
    private let line: String?
    private let lead: Symbol?
    @Binding private var isOn: Bool

    public init(_ title: String, line: String? = nil, lead: Symbol? = nil, isOn: Binding<Bool>) {
        (self.title, self.line, self.lead, _isOn) = (title, line, lead, isOn)
    }

    public var body: some View {
        Button { isOn.toggle() } label: {
            RowLayout(isTall: line != nil) {
                RowWords(title: title, line: line, lead: lead.map { AnyView($0.image()) })
                knob.frame(minHeight: Size.target)
            }
            .contentShape(Rectangle())
        }
        .partButton(Rectangle())
        .toggleValue(isOn)
    }

    private var knob: some View {
        let thumb = isOn ? Size.icon : Space.l
        return Circle().fill(isOn ? Color.onStrong : .sheet)
            .frame(width: thumb, height: thumb)
            .padding(.horizontal, isOn ? Space.xs : Space.s)
            .frame(width: Size.switchWidth, height: Size.switchHeight, alignment: isOn ? .trailing : .leading)
            .background(isOn ? Color.strong : .outline, in: Capsule())
    }
}

/// 4 high, full round, outlineVariant and primary.
public struct ProgressLine: View {
    private let fraction: Double

    public init(_ fraction: Double) { self.fraction = min(max(fraction, 0), 1) }

    public var body: some View {
        Bar(fraction: fraction)
            .accessibilityRepresentation { ProgressView(value: fraction) }
    }
}

private struct Bar: View {
    let fraction: Double

    var body: some View {
        GeometryReader { place in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.rowLine)
                Capsule().fill(Color.strong).frame(width: place.size.width * fraction)
            }
        }
        .frame(height: Size.bar)
    }
}

/// The bar of the player: 4 high, thumb 4 x 20, in a target of 48. While it is dragged it shows the finger's place, and jumps
/// when it is let go. Speaks `spoken`; screen readers change it by `onStep` with -1 or 1.
public struct PlaceBar: View {
    @Environment(\.isEnabled) private var isEnabled
    @GestureState private var dragged: Double?
    private let fraction: Double
    private let spoken: String
    private let onJump: (Double) -> Void
    private let onStep: (Int) -> Void

    public init(fraction: Double, spoken: String, onJump: @escaping (Double) -> Void, onStep: @escaping (Int) -> Void) {
        (self.fraction, self.spoken, self.onJump, self.onStep) = (fraction, spoken, onJump, onStep)
    }

    public var body: some View {
        GeometryReader { place in
            let at = dragged ?? min(max(fraction, 0), 1)
            let width = max(place.size.width, 1)
            ZStack(alignment: .leading) {
                Bar(fraction: at)
                Capsule().fill(Color.strong)
                    .frame(width: Size.thumbWidth, height: Size.thumbHeight)
                    .offset(x: at * (width - Size.thumbWidth))
            }
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .updating($dragged) { drag, place, _ in place = min(max(drag.location.x / width, 0), 1) }
                    .onEnded { drag in onJump(min(max(drag.location.x / width, 0), 1)) })
        }
        .frame(height: Size.target)
        .opacity(isEnabled ? 1 : dimmed)
        .focusRing(Capsule(), adjusts: true)
        #if os(macOS)
        .onMoveCommand { direction in
            guard isEnabled else { return }
            if direction == .left { onStep(-1) }
            if direction == .right { onStep(1) }
        }
        #endif
        .accessibilityElement()
        .accessibilityLabel(Words.placeInText)
        .accessibilityValue(spoken)
        .accessibilityAdjustableAction { direction in
            if isEnabled { onStep(direction == .increment ? 1 : -1) }
        }
    }
}
