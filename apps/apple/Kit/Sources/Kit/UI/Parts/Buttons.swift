import SwiftUI

// All of them are dimmed by `.disabled(true)`, and keep their place.

/// 56 high, full round, primary, titleMedium. As wide as its place.
public struct MainButton: View {
    public init(_ text: String, icon: Symbol? = nil, action: @escaping () -> Void) {}
    public var body: some View { Color.clear }
}

/// As ``MainButton``, in surfaceContainer with onSurface.
public struct SoftButton: View {
    public init(_ text: String, icon: Symbol? = nil, action: @escaping () -> Void) {}
    public var body: some View { Color.clear }
}

/// 40 high in a target of 48, surfaceContainer, labelLarge. As wide as its words.
public struct SmallButton: View {
    public init(_ text: String, icon: Symbol? = nil, action: @escaping () -> Void) {}
    public var body: some View { Color.clear }
}

/// Only words in primary, labelLarge, in a target of 48.
public struct LinkButton: View {
    public init(_ text: String, action: @escaping () -> Void) {}
    public var body: some View { Color.clear }
}

/// 24 in 48. `edge`: pulled out by ``Size/iconInset`` there, so that the icon itself stands on the edge.
public struct IconButton: View {
    public init(_ symbol: Symbol, _ name: String, edge: HorizontalEdge? = nil, action: @escaping () -> Void) {}
    public var body: some View { Color.clear }
}

/// 72 x 56, primary. Disabled: outlineVariant with onSurfaceVariant.
public struct PlayButton: View {
    public init(isRunning: Bool, action: @escaping () -> Void) {}
    public var body: some View { Color.clear }
}
