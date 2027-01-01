import SwiftUI

/// 64 high, titleLarge, `line` below the title in bodyMedium and onSurfaceVariant. On the Mac: without a way back, if `onBack` is nil.
public struct PageHeader<Actions: View>: View {
    public init(_ title: String, line: String? = nil, onBack: (() -> Void)? = nil, @ViewBuilder actions: () -> Actions) {}
    public var body: some View { Color.clear }
}

/// Header, then content that is at most 640 wide, in the middle, and scrolls if it has to. `bottom` stays below, above the keyboard.
public struct Screen<Actions: View, Content: View, Bottom: View>: View {
    public init(
        _ title: String, onBack: (() -> Void)?, @ViewBuilder actions: () -> Actions = { EmptyView() },
        @ViewBuilder content: () -> Content, @ViewBuilder bottom: () -> Bottom = { EmptyView() }
    ) {}
    public var body: some View { Color.clear }
}

/// What is inside a sheet or a popover: the title in titleLarge, `beside` and a cross in one row, then the parts with 16 between
/// them (8 on the Mac). They scroll if there is too little room. The corners and the ground belong to who shows it.
public struct SheetFrame<Beside: View, Content: View>: View {
    public init(
        _ title: String, canClose: Bool = true, onClose: @escaping () -> Void, @ViewBuilder beside: () -> Beside = { EmptyView() },
        @ViewBuilder content: () -> Content
    ) {}
    public var body: some View { Color.clear }
}

/// surfaceContainer, corner 12, 12 and 16 inside, bodyMedium. Announced once.
public struct NoticeCard<Action: View>: View {
    /// `fraction`: a ``ProgressLine`` below the words.
    public init(_ text: String, fraction: Double? = nil, @ViewBuilder action: () -> Action = { EmptyView() }) {}
    public var body: some View { Color.clear }
}

/// 56 high, or 72 with a second line; a line of 1 above it in outlineVariant. The whole row is one button if `action` is given.
/// `end`: at the end of the row, on one edge in all rows.
public struct ListRow<End: View>: View {
    public init(
        _ title: String, line: String? = nil, lead: Symbol? = nil, action: (() -> Void)? = nil,
        @ViewBuilder end: () -> End = { EmptyView() }
    ) {}
    public var body: some View { Color.clear }
}

public struct SwitchRow: View {
    public init(_ title: String, line: String? = nil, lead: Symbol? = nil, isOn: Binding<Bool>) {}
    public var body: some View { Color.clear }
}

/// 4 high, full round, outlineVariant and primary.
public struct ProgressLine: View {
    public init(_ fraction: Double) {}
    public var body: some View { Color.clear }
}

/// The bar of the player: 4 high, thumb 4 x 20, in a target of 48. While it is dragged it shows the finger's place, and jumps
/// when it is let go. Speaks `spoken`; screen readers change it by `onStep` with -1 or 1.
public struct PlaceBar: View {
    public init(fraction: Double, spoken: String, onJump: @escaping (Double) -> Void, onStep: @escaping (Int) -> Void) {}
    public var body: some View { Color.clear }
}
