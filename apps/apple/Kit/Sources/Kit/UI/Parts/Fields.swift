import SwiftUI

/// The chosen one: primaryContainer, onPrimaryContainer. The band: surfaceContainer, 40 high in a target of 48.
public struct Tabs<Value: Hashable>: View {
    public init(_ all: [Value], chosen: Value, title: @escaping (Value) -> String, onChoose: @escaping (Value) -> Void) {}
    public var body: some View { Color.clear }
}

/// One line, 56 high, corner 4, outline of 1, the label small above the words.
public struct NameField: View {
    public init(_ label: String, text: Binding<String>) {}
    public var body: some View { Color.clear }
}

/// As ``NameField``, ``Size/textArea`` high, for several lines.
public struct TextArea: View {
    public init(_ label: String, text: Binding<String>) {}
    public var body: some View { Color.clear }
}

public struct TickBox: View {
    public init(_ text: String, isOn: Binding<Bool>) {}
    public var body: some View { Color.clear }
}

/// Snaps to `step`. Speaks `spoken` as its value.
public struct ValueSlider: View {
    public init(_ name: String, value: Binding<Double>, in range: ClosedRange<Double>, step: Double, spoken: String) {}
    public var body: some View { Color.clear }
}
