#if os(macOS)
import SwiftUI
import Testing
@testable import Kit

/// Every part once, with the words of the board, at normal and at the largest letters.
struct PartPictures {
    @Test func `all parts`() async throws {
        try await picture("PartGallery", height: 2000, Gallery())
    }
    @Test func `all parts at the largest letters`() async throws {
        try await picture("PartGalleryLarge", height: 3400, Gallery().dynamicTypeSize(.accessibility5))
    }
}

private struct Gallery: View {
    var body: some View {
        VStack(alignment: .leading, spacing: Space.l) {
            PageHeader("Alice in Wonderland", line: Words.chapter(1, of: 12), onBack: {}) {
                IconButton(.toc, Words.chapters, edge: .trailing) {}
            }
            parts.padding(.horizontal, Space.l)
        }
        .frame(maxHeight: .infinity, alignment: .top)
    }

    private var parts: some View {
        VStack(alignment: .leading, spacing: Space.l) {
            HStack(spacing: Space.s) {
                MainButton(Words.paste, icon: .contentPaste) {}
                SoftButton(Words.openFile, icon: .folderOpen) {}
            }
            MainButton(Words.start) {}.disabled(true)
            HStack(spacing: Space.s) {
                SmallButton("Otis · Kitten", icon: .arrowDropDown) {}
                SmallButton("Eleanor") {}
                LinkButton(Words.undo) {}
            }
            HStack(spacing: Space.l) {
                IconButton(.replay10, Words.back10) {}.disabled(true)
                PlayButton(isRunning: false) {}
                PlayButton(isRunning: true) {}
                PlayButton(isRunning: false) {}.disabled(true)
            }
            VStack(spacing: 0) {
                ListRow("Otis", lead: .check, action: {}) { IconButton(.playArrow, Words.hear("Otis"), edge: .trailing) {} }
                ListRow(title: "Eleanor", leadView: Color.clear.frame(width: Size.icon, height: Size.icon), action: {}) {
                    IconButton(.playArrow, Words.hear("Eleanor"), edge: .trailing) {}
                }
                ListRow(Words.ownStays, line: Words.ownStaysLine, lead: .lock)
                SwitchRow(Words.captions, line: Words.captionsLine, lead: .closedCaption, isOn: .constant(true))
                SwitchRow(Words.addText, line: Words.addTextLine, isOn: .constant(false))
            }
            Tabs(["Kitten", "Kokoro", "Chatterbox"], chosen: "Kitten", title: { $0 }) { _ in }
            NameField(Words.name, text: .constant(Words.ownDefaultName))
            TextArea(Words.whatHappened, text: .constant("It says “lead” like the metal."))
            TickBox(Words.ownConsent, isOn: .constant(false))
            TickBox(Words.ownConsent, isOn: .constant(true))
            ValueSlider(Words.speed, value: .constant(1.2), in: 0.7...2, step: 0.1, spoken: Words.speed(1.2))
            ProgressLine(0.39)
            PlaceBar(fraction: 0.39, spoken: Words.placeSpoken("0:42", of: "12:02"), onJump: { _ in }, onStep: { _ in })
            NoticeCard(Words.progress("Kokoro", 142, 364), fraction: 0.39) { IconButton(.close, Words.cancelDownload) {} }
            NoticeCard(Words.lastTextInRecent) { LinkButton(Words.undo) {} }
            SheetFrame(Words.speed, onClose: {}, beside: { Text(Words.speed(1.2)).letters(.titleLarge) }) {
                Text(Words.line(.kitten)).letters(.bodyMedium)
            }
            .background(Color.sheet)
            Screen(Words.settings, onBack: {}) {
                ListRow(Words.about, line: Words.aboutLine, lead: .info, action: {})
            } bottom: {
                SoftButton(Words.defaults) {}
            }
            .frame(height: 260)
        }
    }
}
#endif
