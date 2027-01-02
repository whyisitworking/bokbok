import SwiftUI

// All of them are dimmed by `.disabled(true)`, and keep their place.

/// 56 high, full round, primary, titleMedium. As wide as its place.
public struct MainButton: View {
    private let button: BigButton

    public init(_ text: String, icon: Symbol? = nil, action: @escaping () -> Void) {
        button = BigButton(text: text, icon: icon, fill: .strong, ink: .onStrong, greys: true, action: action)
    }
    public var body: some View { button }
}

/// As ``MainButton``, in surfaceContainer with onSurface.
public struct SoftButton: View {
    private let button: BigButton

    public init(_ text: String, icon: Symbol? = nil, action: @escaping () -> Void) {
        button = BigButton(text: text, icon: icon, fill: .container, ink: .ink, greys: false, action: action)
    }
    public var body: some View { button }
}

private struct BigButton: View {
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.isEnabled) private var isEnabled
    let text: String
    let icon: Symbol?
    let fill: Color
    let ink: Color
    /// Disabled, it turns grey like ``PlayButton``, and is not dimmed.
    let greys: Bool
    let action: () -> Void

    var body: some View {
        let isGrey = greys && !isEnabled
        Button(action: action) {
            HStack(spacing: Space.s) {
                if let icon { icon.image() }
                Text(text).letters(.titleMedium).multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
            }
            // With large letters two buttons side by side need the room for their words.
            .padding(.horizontal, typeSize.isAccessibilitySize ? Space.s : Space.xl)
            .padding(.vertical, Space.s)
            .frame(maxWidth: .infinity, minHeight: Size.button)
            .fixedSize(horizontal: false, vertical: true)
            .foregroundColor(isGrey ? .faint : ink)
            .background(isGrey ? Color.rowLine : fill, in: Capsule())
            .contentShape(Capsule())
        }
        .partButton(Capsule(), dims: !greys)
    }
}

/// 40 high in a target of 48, surfaceContainer, labelLarge. As wide as its words.
public struct SmallButton: View {
    private let text: String
    private let icon: Symbol?
    private let action: () -> Void

    public init(_ text: String, icon: Symbol? = nil, action: @escaping () -> Void) {
        (self.text, self.icon, self.action) = (text, icon, action)
    }

    public var body: some View {
        // The arrow of something that opens stands after the words, closer to the end.
        let opens = icon == .arrowDropDown
        Button(action: action) {
            HStack(spacing: Space.s) {
                if let icon, !opens { icon.image(Size.smallIcon) }
                // Squeezed, it shrinks and is never broken.
                Text(text).letters(.labelLarge).lineLimit(1).minimumScaleFactor(0.5)
                if opens { Symbol.arrowDropDown.image(Size.smallIcon) }
            }
            .padding(.leading, Space.l)
            .padding(.trailing, opens ? Space.m : Space.l)
            .padding(.vertical, Space.s)
            .frame(minWidth: Size.target, minHeight: Size.smallButton)
            .fixedSize(horizontal: false, vertical: true)
            .foregroundColor(.ink)
            .background(Color.container, in: Capsule())
            .padding(.vertical, Space.xs)
            .contentShape(Rectangle())
        }
        .partButton(Capsule(), inset: Space.xs)
    }
}

/// Only words in primary, labelLarge, in a target of 48.
public struct LinkButton: View {
    private let text: String
    private let action: () -> Void

    public init(_ text: String, action: @escaping () -> Void) { (self.text, self.action) = (text, action) }

    public var body: some View {
        Button(action: action) {
            Text(text).letters(.labelLarge).foregroundColor(.strong)
                .fixedSize(horizontal: !text.contains(" "), vertical: true)
                .frame(minWidth: Size.target, minHeight: Size.target, alignment: .leading)
                .fixedSize(horizontal: false, vertical: true)
                .contentShape(Rectangle())
        }
        .partButton(RoundedRectangle(cornerRadius: Corner.small))
    }
}

/// 24 in 48. `edge`: pulled out by ``Size/iconInset`` there, so that the icon itself stands on the edge.
public struct IconButton: View {
    private let symbol: Symbol
    private let name: String
    private let edge: HorizontalEdge?
    private let action: () -> Void

    public init(_ symbol: Symbol, _ name: String, edge: HorizontalEdge? = nil, action: @escaping () -> Void) {
        (self.symbol, self.name, self.edge, self.action) = (symbol, name, edge, action)
    }

    public var body: some View {
        Button(action: action) {
            symbol.image().frame(width: Size.target, height: Size.target).contentShape(Rectangle())
        }
        .partButton(Circle())
        .accessibilityLabel(name)
        .padding(.leading, edge == .leading ? -Size.iconInset : 0)
        .padding(.trailing, edge == .trailing ? -Size.iconInset : 0)
    }
}

/// 72 x 56, primary. Disabled: outlineVariant with onSurfaceVariant.
public struct PlayButton: View {
    private let isRunning: Bool
    private let action: () -> Void

    public init(isRunning: Bool, action: @escaping () -> Void) { (self.isRunning, self.action) = (isRunning, action) }

    public var body: some View {
        Button(action: action) { Face(symbol: isRunning ? .pause : .playArrow) }
            .partButton(Capsule(), dims: false)
            .accessibilityLabel(isRunning ? Words.pause : Words.play)
    }

    private struct Face: View {
        @Environment(\.isEnabled) private var isEnabled
        let symbol: Symbol

        var body: some View {
            symbol.image()
                .frame(width: Size.playWidth, height: Size.playHeight)
                .foregroundColor(isEnabled ? .onStrong : .faint)
                .background(isEnabled ? Color.strong : .rowLine, in: Capsule())
                .contentShape(Capsule())
        }
    }
}

extension View {
    /// The look of every button of ours: darker while pressed, dimmed when disabled, ringed when the Mac's keyboard is on it.
    /// `inset`: how much higher the target is than what is drawn, above and below.
    func partButton(_ shape: some InsettableShape, inset: CGFloat = 0, dims: Bool = true) -> some View {
        buttonStyle(PressStyle(shape: shape, inset: inset, dims: dims)).focusRing(shape, inset: inset)
    }

    /// `adjusts`: for what is not a button, and so has to ask for the keyboard itself.
    @ViewBuilder func focusRing(_ shape: some InsettableShape, inset: CGFloat = 0, adjusts: Bool = false) -> some View {
        #if os(macOS)
        modifier(FocusRing(shape: shape, inset: inset, adjusts: adjusts))
        #else
        self
        #endif
    }
}

private struct PressStyle<S: Shape>: ButtonStyle {
    let shape: S
    let inset: CGFloat
    let dims: Bool

    func makeBody(configuration: Configuration) -> some View {
        Pressed(label: configuration.label, isPressed: configuration.isPressed, style: self)
    }

    private struct Pressed: View {
        @Environment(\.isEnabled) private var isEnabled
        let label: ButtonStyleConfiguration.Label
        let isPressed: Bool
        let style: PressStyle

        var body: some View {
            label
                .overlay {
                    style.shape.fill(Color.rowLine.opacity(isPressed ? dimmed : 0))
                        .padding(.vertical, style.inset).allowsHitTesting(false)
                }
                .opacity(isEnabled || !style.dims ? 1 : dimmed)
        }
    }
}

#if os(macOS)
private struct FocusRing<S: InsettableShape>: ViewModifier {
    @FocusState private var isFocused: Bool
    let shape: S
    let inset: CGFloat
    let adjusts: Bool

    func body(content: Content) -> some View {
        let ringed = focusable(content).focused($isFocused).overlay {
            if isFocused {
                shape.strokeBorder(Color.strong, lineWidth: Size.line + Size.line)
                    .padding(.vertical, inset).allowsHitTesting(false)
            }
        }
        // Ours takes the place of the system's ring, where it can be turned off.
        if #available(macOS 14, *) { ringed.focusEffectDisabled() } else { ringed }
    }

    @ViewBuilder private func focusable(_ content: Content) -> some View {
        if !adjusts {
            content
        } else if #available(macOS 14, *) {
            // Only under "Keyboard navigation", as a button: a click does not take the keyboard.
            content.focusable(interactions: .activate)
        } else {
            content.focusable()
        }
    }
}
#endif
