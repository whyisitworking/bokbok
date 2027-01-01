import SwiftUI

struct RecentScreen: View {
    let parts: Parts
    let shell: Shell
    var body: some View { Color.clear }
}

/// The rows, newest first, with the notice for undoing above them. Also the Mac's sidebar.
public struct RecentList: View {
    /// On the Mac: rows of 64 with a corner of 12, the open one in primaryContainer.
    public enum Style { case page, sidebar }
    public init(_ parts: Parts, style: Style, onOpened: @escaping () -> Void = {}) {}
    public var body: some View { Color.clear }
}

/// Days of the calendar between two moments: 1 for yesterday evening, also shortly after midnight.
nonisolated func daysAgo(_ date: Date, now: Date, calendar: Calendar = .current) -> Int { fatalError("Task 19") }
