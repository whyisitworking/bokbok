import Foundation
import Testing
@testable import Kit

#if os(macOS)
import SwiftUI

struct SmallPictures {
    /// The sheets of the board, with the height that each takes there.
    @Test func sheets() async throws {
        let all: [(String, CGFloat)] = [
            ("Sleep", 312), ("Chapters", 368), ("LinkOnly", 136), ("FileFailed", 208), ("FileLocked", 184), ("EngineDelete", 280),
            ("OwnDelete", 280),
        ]
        for (name, height) in all {
            let board = try #require(Board.show(name))
            let sheet = try #require(board.parts.page.state.value.sheet)
            try await picture(name, height: height, SheetView(sheet, board.parts, board.shell))
        }
    }

    @Test func pages() async throws {
        for name in ["Recent", "RecentUndo", "RecentEmpty"] {
            let board = try #require(Board.show(name))
            try await picture(name, RouteView(.recent, board.parts, board.shell))
        }
    }

    @Test func sidebar() async throws {
        for (name, scene) in [("Sidebar", "Recent"), ("SidebarUndo", "RecentUndo"), ("SidebarEmpty", "RecentEmpty")] {
            let board = try #require(Board.show(scene))
            if scene == "Recent" { board.parts.page.open(board.library.recent.value[1].id) }
            try await picture(name, width: Size.sidebar, height: Size.window.height,
                RecentList(board.parts, style: .sidebar).background(Color.container))
        }
    }

    /// The last chapter of many is open: the list has to come up at it.
    @Test func `chapters far down`() async throws {
        let board = try #require(Board.show("Chapters"))
        let id = try board.library.addBook("Long", (1...60).map { BookChapter(title: "Part \($0)", text: "Text.") })
        try board.library.update(id) { $0.chapter = 44 }
        board.parts.page.open(id)
        try await picture("ChaptersFar", height: 600, SheetView(.chapters, board.parts, board.shell))
    }

    @Test func `the largest letters`() async throws {
        for name in ["Recent", "RecentUndo", "RecentEmpty"] {
            let board = try #require(Board.show(name))
            try await picture("\(name)Large", RouteView(.recent, board.parts, board.shell).dynamicTypeSize(.accessibility5))
        }
        for name in ["Sleep", "Chapters", "EngineDelete", "FileFailed"] {
            let board = try #require(Board.show(name))
            let sheet = try #require(board.parts.page.state.value.sheet)
            try await picture("\(name)Large", height: 760,
                SheetView(sheet, board.parts, board.shell).dynamicTypeSize(.accessibility5))
        }
    }
}
#endif

struct DaysAgoTests {
    @Test func `days of the calendar`() throws {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = try #require(TimeZone(identifier: "Europe/Berlin"))
        func date(_ month: Int, _ day: Int, _ hour: Int, _ minute: Int) throws -> Date {
            try #require(calendar.date(from: DateComponents(year: 2027, month: month, day: day, hour: hour, minute: minute)))
        }
        func days(_ then: Date, _ now: Date) -> Int { daysAgo(then, now: now, calendar: calendar) }

        #expect(try days(date(1, 1, 0, 1), date(1, 1, 23, 59)) == 0)
        #expect(try days(date(1, 1, 23, 59), date(1, 2, 0, 1)) == 1)
        // Summer time begins on 28 March and ends on 31 October.
        #expect(try days(date(3, 28, 0, 30), date(3, 29, 0, 10)) == 1)
        #expect(try days(date(10, 31, 0, 10), date(11, 1, 23, 50)) == 1)
    }
}
