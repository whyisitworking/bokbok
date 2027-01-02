#if os(macOS)
import AppKit
import Testing
@testable import Kit

struct SpokenTextTests {
    private func view(_ content: SpokenContent, _ actions: SpokenActions = SpokenActions()) -> SpokenScroll {
        let view = SpokenScroll(SpokenText.Keeper())
        view.frame = CGRect(x: 0, y: 0, width: 600, height: 400)
        view.show(content, actions)
        view.layoutSubtreeIfNeeded()
        return view
    }
    @Test func `long paragraphs are broken for the screen, never in the text`() {
        let text = String(repeating: "And then we went on to the next one 🙂. ", count: 500)
        var typed = ""
        let view = view(SpokenContent(text: text, version: 1), SpokenActions(typed: { text, _ in typed = text }))
        #expect(view.words.string != text && view.words.string.utf16.count == text.utf16.count)
        view.words.insertText("X", replacementRange: NSRange(location: 0, length: 0))
        #expect(typed == "X" + text)
    }
    @Test func `a line break typed at a break of the screen stays`() throws {
        let text = String(repeating: "And then we went on to the next one. ", count: 500)
        var typed = ""
        let view = view(SpokenContent(text: text, version: 1), SpokenActions(typed: { text, _ in typed = text }))
        let place = (view.words.string as NSString).range(of: "\n").location + 1
        // As autocorrection and input methods do: at a place of their own.
        view.words.insertText("\n", replacementRange: NSRange(location: place, length: 0))
        #expect(typed == text.part(0..<place) + "\n" + text.part(place..<text.length))
    }
    @Test func `each sentence is an element that plays from there`() throws {
        var jumps: [Int] = []
        let text = "One here. Two here. Three here."
        let view = view(
            SpokenContent(text: text, version: 1, isEditing: false, sentences: splitSentences(text)), SpokenActions(jump: { jumps.append($0) }))
        let elements = try #require(view.words.accessibilityChildren() as? [any NSAccessibilityProtocol])
        #expect(elements.map { $0.accessibilityLabel() } == ["One here.", "Two here.", "Three here."])
        #expect(elements[1].accessibilityPerformPress() && jumps == [1])
    }
    @Test func `what is filled in is not told as typed`() {
        var told = 0
        let actions = SpokenActions(typed: { _, _ in told += 1 })
        let view = view(SpokenContent(text: "One.", version: 1), actions)
        view.show(SpokenContent(text: "Two.", version: 2), actions)
        #expect(told == 0 && view.words.string == "Two.")
    }
}
#endif
