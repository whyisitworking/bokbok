#if os(macOS)
import SwiftUI
import Testing
@testable import Kit

struct SettingsPictures {
    @Test func scenes() async throws {
        for name in ["Settings", "Downloads", "Advanced", "Report", "ReportSent", "About"] {
            let board = try #require(Board.show(name))
            try await picture(name, RouteView(try #require(board.shell.path.last), board.parts, board.shell))
        }
        let mac = try #require(Board.show("MacSettings"))
        try await picture("MacSettings", width: Size.window.width - Size.sidebar, height: Size.window.height,
            RouteView(mac.shell.settings, mac.parts, mac.shell))
    }

    @Test func `texts and states`() async throws {
        let board = try #require(Board.show("Downloads"))
        board.downloads.set(.nano, .running(received: 40_000_000, total: 95_000_000))
        board.downloads.set(.mini, .waiting)
        board.downloads.set(.kokoro, .stopped(received: 142_000_000, total: 364_000_000))
        board.downloads.set(.voiceMaker, .noSpace(needed: 268_000_000, free: 100_000_000))
        try await picture("DownloadsStates", RouteView(.downloads, board.parts, board.shell))
        try await picture("Licences", RouteView(.licences, board.parts, board.shell))
        try await picture("Privacy", RouteView(.privacy, board.parts, board.shell))
    }

    @Test func `the largest letters`() async throws {
        for name in ["Settings", "Downloads", "Advanced", "Report", "ReportSent", "About"] {
            let board = try #require(Board.show(name))
            try await picture("\(name)Large", height: 1900,
                RouteView(try #require(board.shell.path.last), board.parts, board.shell).dynamicTypeSize(.accessibility5))
        }
    }
}
#endif
