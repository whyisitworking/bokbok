#if os(macOS)
import SwiftUI
import Testing
@testable import Kit

struct OwnPictures {
    @Test(arguments: ["OwnStart", "OwnRead", "OwnRecording", "OwnListen", "OwnMaking", "OwnMaking2", "OwnReady", "OwnShort"])
    func `a screen`(_ name: String) async throws {
        let board = Board.show(name)!
        try await picture(name, RouteView(.ownVoice, board.parts, board.shell))
    }
    @Test func `the sheet`() async throws {
        let board = Board.show("OwnMic")!
        try await picture("OwnMic", height: 240, SheetView(.microphoneOff, board.parts, board.shell).background(Color.sheet))
    }
    @Test func `in the window of the Mac`() async throws {
        let board = Board.show("OwnStart")!
        try await picture("OwnStartWindow", width: 800, height: 656, RouteView(.ownVoice, board.parts, board.shell))
    }
    @Test(arguments: ["OwnStart", "OwnShort", "OwnListen"])
    func `at the largest letters`(_ name: String) async throws {
        let board = Board.show(name)!
        try await picture(name + "Large", RouteView(.ownVoice, board.parts, board.shell).dynamicTypeSize(.accessibility5))
    }
}
#endif
