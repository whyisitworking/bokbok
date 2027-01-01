#if os(macOS)
import SwiftUI
import Testing
@testable import Kit

struct SavePictures {
    @Test(arguments: [("Save", 400.0), ("Saving", 208), ("Saved", 348), ("SaveBook", 400), ("SaveFailed", 288)])
    func `a sheet`(_ name: String, _ height: Double) async throws {
        let board = Board.show(name)!
        try await picture(name, height: height, SheetView(.save, board.parts, board.shell).background(Color.sheet))
    }
    @Test func `at the largest letters`() async throws {
        let board = Board.show("SaveBook")!
        try await picture(
            "SaveLarge", height: 900,
            SheetView(.save, board.parts, board.shell).background(Color.sheet).dynamicTypeSize(.accessibility5))
        let done = Board.show("Saved")!
        try await picture(
            "SavedLarge", height: 900,
            SheetView(.save, done.parts, done.shell).background(Color.sheet).dynamicTypeSize(.accessibility5))
    }
}
#endif
