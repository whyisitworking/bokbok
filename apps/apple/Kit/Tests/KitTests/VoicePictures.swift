#if os(macOS)
import SwiftUI
import Testing
@testable import Kit

/// The scenes of the voices, as sheets at the bottom of a phone.
@Suite(.serialized) struct VoicePictures {
    @Test func scenes() async throws {
        for scene in Board.voiceScenes {
            // The device that cannot run Chatterbox is a board of its own.
            let board = scene.name == "NotSupported" ? Board(text: Board.script, hasChatterbox: false) : Board(text: Board.script)
            scene.prepare(board)
            try await picture(scene.name, sheet(board))
        }
    }

    @Test func `voices at the largest letters`() async throws {
        let board = Board.show("VoiceKokoro")!
        try await picture("VoiceKokoroLarge", sheet(board).dynamicTypeSize(.accessibility5))
    }

    @Test func `speed and mix at the largest letters`() async throws {
        try await picture("SpeedLarge", sheet(Board.show("Speed")!).dynamicTypeSize(.accessibility5))
        try await picture("MixLarge", sheet(Board.show("Mix")!).dynamicTypeSize(.accessibility5))
    }

    private func sheet(_ board: Board) -> some View {
        VStack(spacing: 0) {
            Spacer(minLength: 0)
            SheetView(board.parts.page.state.value.sheet!, board.parts, board.shell).background(Color.sheet)
        }
        .background(Color.scrim)
    }
}
#endif
