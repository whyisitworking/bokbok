#if os(macOS)
import AppKit
#else
import UIKit
#endif

/// Draws the text in the colour of what has been spoken, and a ground behind the word that is heard. Nothing is laid out again
/// when the voice moves on: only the changed characters are drawn again.
nonisolated final class SpokenLayout: NSLayoutManager {
    private(set) var spoken = 0
    private(set) var marked = NSRange(location: 0, length: 0)
    private var color: PlatformColor?

    func show(spoken: Int, marked: Range<Int>?) {
        let length = textStorage?.length ?? 0
        let now = min(max(spoken, 0), length)
        let mark = marked.map { NSRange($0.clamped(to: 0..<length)) } ?? NSRange(location: 0, length: 0)
        if now == self.spoken && mark == self.marked { return }
        let changed = [NSRange(location: min(now, self.spoken), length: abs(now - self.spoken)), mark, self.marked]
        (self.spoken, self.marked) = (now, mark)
        for range in changed where range.length > 0 && range.location < length {
            invalidateDisplay(forCharacterRange: NSIntersectionRange(range, NSRange(location: 0, length: length)))
        }
    }

    override func drawBackground(forGlyphRange glyphs: NSRange, at origin: CGPoint) {
        super.drawBackground(forGlyphRange: glyphs, at: origin)
        let word = NSIntersectionRange(glyphRange(forCharacterRange: withoutSpace(marked), actualCharacterRange: nil), glyphs)
        if word.length == 0 { return }
        PlatformColor(.pale).setFill()
        enumerateLineFragments(forGlyphRange: word) { _, used, container, line, _ in
            let part = NSIntersectionRange(line, word)
            if part.length == 0 { return }
            let box = self.boundingRect(forGlyphRange: part, in: container)
            let ground = CGRect(x: box.minX, y: used.minY, width: box.width, height: used.height).offsetBy(dx: origin.x, dy: origin.y)
            #if os(macOS)
            NSBezierPath(roundedRect: ground, xRadius: Corner.small, yRadius: Corner.small).fill()
            #else
            UIBezierPath(roundedRect: ground, cornerRadius: Corner.small).fill()
            #endif
        }
    }

    override func drawGlyphs(forGlyphRange glyphs: NSRange, at origin: CGPoint) {
        let end = glyphIndexForCharacter(at: spoken)
        let word = glyphRange(forCharacterRange: marked, actualCharacterRange: nil)
        func draw(_ from: Int, _ to: Int, _ color: PlatformColor?) {
            let part = NSIntersectionRange(NSRange(location: from, length: max(to - from, 0)), glyphs)
            if part.length == 0 { return }
            self.color = color
            super.drawGlyphs(forGlyphRange: part, at: origin)
            self.color = nil
        }
        let strong = PlatformColor(.strong), pale = PlatformColor(.onPale)
        if word.length == 0 {
            draw(0, spoken == 0 ? 0 : end, strong)
            draw(spoken == 0 ? 0 : end, .max, nil)
        } else {
            let after = max(end, NSMaxRange(word))
            draw(0, min(word.location, end), strong)
            draw(min(word.location, end), word.location, nil)
            draw(word.location, NSMaxRange(word), pale)
            draw(NSMaxRange(word), after, strong)
            draw(after, .max, nil)
        }
    }

    override func showCGGlyphs(
        _ glyphs: UnsafePointer<CGGlyph>, positions: UnsafePointer<CGPoint>, count: Int, font: PlatformFont,
        textMatrix: CGAffineTransform, attributes: [NSAttributedString.Key: Any] = [:], in context: CGContext
    ) {
        if let color { context.setFillColor(color.cgColor) }
        super.showCGGlyphs(
            glyphs, positions: positions, count: count, font: font, textMatrix: textMatrix, attributes: attributes, in: context)
    }

    /// A sentence ends with its space, which has no ground.
    private func withoutSpace(_ range: NSRange) -> NSRange {
        guard let text = textStorage?.mutableString, range.length > 0 else { return range }
        var range = range
        while range.length > 0, let last = Unicode.Scalar(text.character(at: NSMaxRange(range) - 1)), last.properties.isWhitespace {
            range.length -= 1
        }
        return range
    }
}
