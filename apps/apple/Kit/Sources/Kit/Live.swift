import SwiftUI

/// A value that others follow. Everybody is told at once, on the main actor, when it changes.
public final class Live<Value: Equatable>: ObservableObject {
    public private(set) var value: Value
    private var watchers: [(Value) -> Void] = []

    public init(_ value: Value) { self.value = value }

    public func set(_ new: Value) {
        if new == value { return }
        objectWillChange.send()
        value = new
        watchers.forEach { $0(new) }
    }

    public func change(_ edit: (inout Value) -> Void) {
        var new = value
        edit(&new)
        set(new)
    }

    /// For as long as this exists. Not called with the value of now. `watcher` must not change this value itself.
    public func watch(_ watcher: @escaping (Value) -> Void) { watchers.append(watcher) }
}

/// Draws its content again when the value changes: `Watch(parts.player.state) { player in … }`.
public struct Watch<Value: Equatable, Content: View>: View {
    @ObservedObject private var live: Live<Value>
    private let content: (Value) -> Content

    public init(_ live: Live<Value>, @ViewBuilder content: @escaping (Value) -> Content) {
        self.live = live
        self.content = content
    }

    public var body: some View { content(live.value) }
}
