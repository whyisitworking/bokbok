#if os(macOS)
import SwiftUI
import Testing
@testable import Kit

/// The text, the notice and the player of every scene, under an empty header: the shells make the header.
struct PagePictures {
    nonisolated private static let phone = [
        "Main", "Preparing", "Playing", "Done", "Empty", "Typing", "Script", "Paused", "NotEnglish", "Waiting", "Downloading",
        "DownloadReady", "VoiceSwitched", "DownloadStopped", "Received", "Book", "BookPlaying", "BookTimer", "BookBack", "Call",
    ]

    private func page(_ name: String) throws -> some View {
        let board = try #require(Board.show(name))
        return VStack(spacing: 0) {
            Color.clear.frame(height: Size.topBar)
            PageText(board.parts, board.shell)
            PageNotice(board.parts)
            PlayerBlock(board.parts, board.shell)
        }
    }

    @Test(arguments: phone) func `as on the phone`(name: String) async throws {
        try await picture(name, page(name))
    }
    @Test(arguments: ["Playing", "Book", "BookTimer", "Empty"]) func `as in the Mac's window`(name: String) async throws {
        try await picture("Mac\(name)Column", width: 800, height: 720, page(name))
    }
    /// The smallest window of the Mac leaves this much.
    @Test func `in the smallest window`() async throws {
        try await picture("MacSmallColumn", width: 520, height: 560, page("BookTimer"))
    }
    @Test(arguments: ["Done", "Empty", "DownloadStopped", "BookTimer"]) func `at the largest letters`(name: String) async throws {
        try await picture("\(name)Large", page(name).dynamicTypeSize(.accessibility5))
    }
}
#endif
