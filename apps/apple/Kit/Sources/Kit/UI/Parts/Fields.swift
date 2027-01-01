import SwiftUI

/// The chosen one: primaryContainer, onPrimaryContainer. The band: surfaceContainer, 40 high in a target of 48.
public struct Tabs<Value: Hashable>: View {
    @Environment(\.isEnabled) private var isEnabled
    private let all: [Value]
    private let chosen: Value
    private let title: (Value) -> String
    private let onChoose: (Value) -> Void

    public init(_ all: [Value], chosen: Value, title: @escaping (Value) -> String, onChoose: @escaping (Value) -> Void) {
        (self.all, self.chosen, self.title, self.onChoose) = (all, chosen, title, onChoose)
    }

    public var body: some View {
        HStack(spacing: 0) {
            ForEach(all, id: \.self) { value in
                let isChosen = value == chosen
                Button { onChoose(value) } label: {
                    Text(title(value)).letters(.labelLarge).lineLimit(1).minimumScaleFactor(0.5)
                        .padding(.horizontal, Space.xs)
                        .frame(maxWidth: .infinity, minHeight: Size.smallButton)
                        .fixedSize(horizontal: false, vertical: true)
                        .foregroundColor(isChosen ? .onPale : .ink)
                        .background(isChosen ? Color.pale : .clear, in: Capsule())
                        .padding(.vertical, Space.xs)
                        .contentShape(Rectangle())
                }
                // The band dims as one.
                .partButton(Capsule(), inset: Space.xs, dims: false)
                .accessibilityAddTraits(isChosen ? .isSelected : [])
            }
        }
        .background { Capsule().fill(Color.container).padding(.vertical, Space.xs) }
        .opacity(isEnabled ? 1 : dimmed)
    }
}

/// One line, 56 high, corner 4, outline of 1, the label small above the words.
public struct NameField: View {
    @FocusState private var isFocused: Bool
    private let label: String
    @Binding private var text: String

    public init(_ label: String, text: Binding<String>) { (self.label, _text) = (label, text) }

    public var body: some View {
        Boxed(label: label, isFocused: isFocused) {
            TextField("", text: $text)
                .textFieldStyle(.plain)
                .letters(.bodyLarge)
                .focused($isFocused)
                .accessibilityLabel(label)
                .padding(.horizontal, Space.l)
                .frame(minHeight: Size.button)
                .fixedSize(horizontal: false, vertical: true)
                .contentShape(Rectangle())
                .onTapGesture { isFocused = true }
        }
    }
}

/// As ``NameField``, ``Size/textArea`` high, for several lines.
public struct TextArea: View {
    @FocusState private var isFocused: Bool
    private let label: String
    @Binding private var text: String

    public init(_ label: String, text: Binding<String>) { (self.label, _text) = (label, text) }

    public var body: some View {
        // The system's editor has room of its own around the words: these make 16 with it.
        #if os(macOS)
        let above = Space.l
        #else
        let above = Space.s
        #endif
        Boxed(label: label, isFocused: isFocused) {
            TextEditor(text: $text)
                .scrollContentBackground(.hidden)
                .letters(.bodyLarge)
                .focused($isFocused)
                .accessibilityLabel(label)
                .padding(.horizontal, Space.m)
                .padding(.top, above)
                .frame(height: Size.textArea)
        }
    }
}

/// The label and the outline of a field.
private struct Boxed<Content: View>: View {
    @Environment(\.isEnabled) private var isEnabled
    let label: String
    let isFocused: Bool
    @ViewBuilder let content: Content

    var body: some View {
        #if os(macOS)
        let ringed = isFocused
        #else
        let ringed = false
        #endif
        VStack(alignment: .leading, spacing: Space.xs) {
            Text(label).letters(.bodyMedium).foregroundColor(.faint).accessibilityHidden(true)
            content
                .foregroundColor(.ink)
                .background(Color.sheet, in: RoundedRectangle(cornerRadius: Corner.small))
                .overlay {
                    RoundedRectangle(cornerRadius: Corner.small)
                        .strokeBorder(ringed ? Color.strong : .outline, lineWidth: ringed ? Size.line + Size.line : Size.line)
                        .allowsHitTesting(false)
                }
        }
        .opacity(isEnabled ? 1 : dimmed)
    }
}

public struct TickBox: View {
    private let text: String
    @Binding private var isOn: Bool

    public init(_ text: String, isOn: Binding<Bool>) { (self.text, _isOn) = (text, isOn) }

    public var body: some View {
        Button { isOn.toggle() } label: {
            HStack(spacing: Space.m) {
                box
                Text(text).letters(.bodyLarge).multilineTextAlignment(.leading).fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
            }
            .foregroundColor(.ink)
            .frame(minHeight: Size.target)
            .fixedSize(horizontal: false, vertical: true)
            .contentShape(Rectangle())
        }
        .partButton(RoundedRectangle(cornerRadius: Corner.small))
        .toggleValue(isOn)
    }

    private var box: some View {
        let shape = RoundedRectangle(cornerRadius: Corner.small)
        return ZStack {
            if isOn {
                shape.fill(Color.strong)
                Symbol.check.image(Size.smallIcon).foregroundColor(.onStrong)
            } else {
                shape.strokeBorder(Color.outline, lineWidth: Size.line)
            }
        }
        .frame(width: Size.icon, height: Size.icon)
    }
}

extension View {
    /// What a screen reader says of a thing that is on or off.
    @ViewBuilder func toggleValue(_ isOn: Bool) -> some View {
        if #available(iOS 17, macOS 14, *) {
            accessibilityAddTraits(.isToggle).accessibilityValue(isOn ? "1" : "0")
        } else {
            accessibilityValue(isOn ? "1" : "0")
        }
    }
}

/// Snaps to `step`. Speaks `spoken` as its value.
public struct ValueSlider: View {
    @Environment(\.isEnabled) private var isEnabled
    private let name: String
    @Binding private var value: Double
    private let range: ClosedRange<Double>
    private let step: Double
    private let spoken: String

    public init(_ name: String, value: Binding<Double>, in range: ClosedRange<Double>, step: Double, spoken: String) {
        (self.name, _value, self.range, self.step, self.spoken) = (name, value, range, step, spoken)
    }

    public var body: some View {
        let thumb = Space.l
        GeometryReader { place in
            let length = range.upperBound - range.lowerBound
            let way = max(place.size.width - thumb, 1)
            let at = way * min(max((value - range.lowerBound) / length, 0), 1)
            ZStack(alignment: .leading) {
                Capsule().fill(Color.rowLine).frame(height: Space.s)
                Capsule().fill(Color.strong).frame(width: at + thumb / (1 + 1), height: Space.s)
                Circle().fill(Color.strong).frame(width: thumb, height: thumb).offset(x: at)
            }
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).onChanged { drag in
                set(range.lowerBound + length * (drag.location.x - thumb / (1 + 1)) / way)
            })
        }
        .frame(height: Size.target)
        .opacity(isEnabled ? 1 : dimmed)
        .focusRing(Capsule(), adjusts: true)
        #if os(macOS)
        .onMoveCommand { direction in
            if direction == .left { set(value - step) }
            if direction == .right { set(value + step) }
        }
        #endif
        .accessibilityElement()
        .accessibilityLabel(name)
        .accessibilityValue(spoken)
        .accessibilityAdjustableAction { direction in
            set(direction == .increment ? value + step : value - step)
        }
    }

    private func set(_ wanted: Double) {
        guard isEnabled else { return }
        // Divided, not multiplied: 12 / 10 is 1.2, but 12 * 0.1 is a little more.
        let perOne = 1 / step
        let new = min(max((wanted * perOne).rounded() / perOne, range.lowerBound), range.upperBound)
        if new != value { value = new }
    }
}
