#if os(macOS)
import AppKit
import SwiftUI
import Testing
@testable import Kit

/// Draws a view into apps/apple/build/pictures/<name>.png, light and dark side by side, as large as on the board.
/// For looking at it: nothing is compared.
func picture(_ name: String, width: CGFloat = 390, height: CGFloat = 844, _ view: some View) async throws {
    let folder = URL(filePath: #filePath).deletingLastPathComponent().appending(path: "../../../build/pictures").standardized
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let both = HStack(spacing: 0) {
        ForEach([ColorScheme.light, .dark], id: \.self) { scheme in
            Group { view }.frame(width: width, height: height).background(Color.surface).foregroundColor(.ink)
                .environment(\.colorScheme, scheme).clipped()
        }
    }
    let size = CGSize(width: width * 2, height: height)
    let window = NSWindow(contentRect: CGRect(origin: CGPoint(x: -5000, y: -5000), size: size), styleMask: .borderless, backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    let host = NSHostingView(rootView: both)
    host.frame = CGRect(origin: .zero, size: size)
    window.contentView = host
    window.orderBack(nil)
    host.layoutSubtreeIfNeeded()
    try await Task.sleep(for: .milliseconds(200))
    let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds)!
    host.cacheDisplay(in: host.bounds, to: bitmap)
    window.orderOut(nil)
    try bitmap.representation(using: .png, properties: [:])!.write(to: folder.appending(path: "\(name).png"))
}

struct PictureTests {
    @Test func tokens() async throws {
        try await picture("tokens", height: 480, VStack(alignment: .leading, spacing: Space.s) {
            ForEach(Array(Letters.allCases.enumerated()), id: \.offset) { _, letters in Text("Bokbok reads \(String(describing: letters))").letters(letters) }
            HStack { ForEach([Symbol.playArrow, .settings, .menuBook, .replay10], id: \.self) { $0.image() } }.foregroundColor(.strong)
            SpokenText(content: SpokenContent(text: Board.script, version: 1, isEditing: false, spokenUntil: 20, marked: 16..<20), actions: SpokenActions())
        }.padding(Space.l))
    }
}
#endif
