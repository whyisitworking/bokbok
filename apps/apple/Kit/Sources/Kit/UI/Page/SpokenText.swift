import SwiftUI

/// What the text view needs to know. The same on both devices.
struct SpokenContent: Equatable {
    var text = ""
    /// See ``PageState/version``.
    var version = 0
    var cursor = 0
    var isEditing = true
    /// Typing is not possible now, for example while a file is saved.
    var isLocked = false
    var sentences: [Range<Int>] = []
    var spokenUntil = 0
    /// The word that is heard, or the sentence that comes next.
    var marked: Range<Int>?
    /// Where the voice is. The page follows it until the person scrolls.
    var place: Int?
    /// Rises with every Play and jump: the page follows again.
    var asked = 0
    /// Rises when the keyboard is wanted: with the pencil.
    var focus = 0
    var growth: CGFloat = 1
    /// The first line is the title of a chapter.
    var hasTitle = false
    /// Stands where the text will be, while there is none.
    var hint = ""
}

struct SpokenActions {
    var typed: (_ text: String, _ cursor: Int) -> Void = { _, _ in }
    var jump: (_ sentence: Int) -> Void = { _ in }
}

/// The attributes of all of the text.
func spokenAttributes(_ growth: CGFloat, _ letters: Letters = .headlineSmall, below: CGFloat = 0) -> [NSAttributedString.Key: Any] {
    let style = NSMutableParagraphStyle()
    let line = letters.lineHeight * growth
    (style.minimumLineHeight, style.maximumLineHeight) = (line, line)
    style.paragraphSpacing = below
    let font = letters.font(growth: growth)
    #if os(macOS)
    let raised = (line - font.ascender + font.descender) / 2
    #else
    let raised = (line - font.lineHeight) / 2
    #endif
    return [.font: font, .foregroundColor: PlatformColor(.ink), .paragraphStyle: style, .baselineOffset: raised]
}

/// A paragraph longer than this is laid out too slowly.
nonisolated private let longestParagraph = 2_000

extension NSAttributedString.Key {
    /// On a line break that stands for a space of the text.
    fileprivate static let soft = NSAttributedString.Key("soft")
}

extension NSTextStorage {
    /// Gives the first line the letters of a title, with 16 below it.
    func setTitle(_ growth: CGFloat) {
        let line = mutableString.paragraphRange(for: NSRange(location: 0, length: 0))
        let after = NSMaxRange(line)
        let isEmptyLineNext = after < length && mutableString.character(at: after) == 10
        addAttributes(spokenAttributes(growth, .titleLarge, below: isEmptyLineNext ? 0 : Space.l), range: line)
        guard isEmptyLineNext else { return }
        // The empty line is the whole gap.
        let gap = NSMutableParagraphStyle()
        (gap.minimumLineHeight, gap.maximumLineHeight) = (Space.l, Space.l)
        let empty = NSRange(location: after, length: 1)
        addAttribute(.paragraphStyle, value: gap, range: empty)
        removeAttribute(.baselineOffset, range: empty)
    }
    /// Fills it with a text. In very long paragraphs, spaces between sentences become line breaks, so every place stays the same.
    func fill(_ text: String, _ attributes: [NSAttributedString.Key: Any]) {
        let all = NSMutableAttributedString(string: text, attributes: attributes)
        for place in softBreaks(text) {
            let space = NSRange(location: place, length: 1)
            all.replaceCharacters(in: space, with: "\n")
            all.addAttribute(.soft, value: true, range: space)
        }
        setAttributedString(all)
    }
    /// The text that was put in or typed, without those line breaks.
    var plain: String {
        var soft: [NSRange] = []
        enumerateAttribute(.soft, in: NSRange(location: 0, length: length)) { value, range, _ in if value != nil { soft.append(range) } }
        if soft.isEmpty { return string }
        let text = NSMutableString(string: string)
        for range in soft where text.substring(with: range) == "\n" { text.replaceCharacters(in: range, with: " ") }
        return text as String
    }
    /// After typing or pasting at this place.
    func needsBreaks(at place: Int) -> Bool {
        mutableString.paragraphRange(for: NSRange(location: min(place, length), length: 0)).length > longestParagraph * 2
    }
}

/// The places of spaces to break at, each at the end of a sentence.
nonisolated private func softBreaks(_ text: String, longest: Int = longestParagraph) -> [Int] {
    let units = Array(text.utf16)
    var places: [Int] = []
    for line in units.split(separator: 10, omittingEmptySubsequences: false) {
        if line.count <= longest * 2 { continue }
        var from = line.startIndex
        for sentence in splitSentences(String(decoding: line, as: UTF16.self)) {
            let end = line.startIndex + sentence.upperBound
            if end - from >= longest, end < line.endIndex, units[end - 1] == 32 {
                places.append(end - 1)
                from = end
            }
        }
    }
    return places
}

/// The one text of the page, for typing and for reading. It scrolls by itself.
struct SpokenText {
    var content: SpokenContent
    var actions: SpokenActions
}

extension SpokenText {
    /// What both views do alike. They call it and give it their geometry.
    final class Keeper: NSObject {
        var content = SpokenContent()
        var actions = SpokenActions()
        var follows = true
        /// While the view is filled from here, its own messages say nothing new.
        var isFilling = false
        /// Where the person's last change went.
        private var typedRange: NSRange?

        func willType(_ text: String, at range: NSRange) { typedRange = NSRange(location: range.location, length: text.length) }
        /// What was typed is never a break of the screen, though the view may give it the mark of the one before.
        func unmarkTyped(_ storage: NSTextStorage) {
            guard let typedRange, NSMaxRange(typedRange) <= storage.length else { return }
            storage.removeAttribute(.soft, range: typedRange)
            self.typedRange = nil
        }

        /// The view has to be drawn anew, not only the changed words: the hint comes, goes or changes.
        func changesHint(from old: SpokenContent) -> Bool {
            content.version != old.version || content.growth != old.growth || content.hint != old.hint
        }
        /// The same while typing, with the first character and without the last.
        func changesHint(length: Int) -> Bool { content.text.isEmpty != (length == 0) }
        /// The words of a sentence, as a screen reader says them.
        func spoken(_ sentence: Int) -> String {
            content.text.part(content.sentences[sentence]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        var hintAttributes: [NSAttributedString.Key: Any] {
            var attributes = spokenAttributes(content.growth)
            attributes[.foregroundColor] = PlatformColor(.faint)
            return attributes
        }
    }
    func makeCoordinator() -> Keeper { Keeper() }
}

#if os(macOS)
extension SpokenText: NSViewRepresentable {
    func makeNSView(context: Context) -> SpokenScroll { SpokenScroll(context.coordinator) }
    func updateNSView(_ view: SpokenScroll, context: Context) { view.show(content, actions) }
}

final class SpokenScroll: NSScrollView, NSTextViewDelegate {
    private let keeper: SpokenText.Keeper
    let layout = SpokenLayout()
    let words: SpokenTextView
    /// The text view's own, so that it can be emptied for another page.
    private let undo = UndoManager()

    init(_ keeper: SpokenText.Keeper) {
        self.keeper = keeper
        let storage = NSTextStorage(), container = NSTextContainer(size: CGSize(width: 0, height: CGFloat.greatestFiniteMagnitude))
        storage.addLayoutManager(layout)
        layout.allowsNonContiguousLayout = true
        layout.addTextContainer(container)
        container.widthTracksTextView = false
        container.lineFragmentPadding = 0
        words = SpokenTextView(frame: .zero, textContainer: container)
        super.init(frame: .zero)
        words.keepStorage(storage)
        words.delegate = self
        words.keeper = keeper
        words.drawsBackground = false
        words.isRichText = false
        words.allowsUndo = true
        words.isVerticallyResizable = true
        words.autoresizingMask = .width
        words.maxSize = CGSize(width: CGFloat.greatestFiniteMagnitude, height: .greatestFiniteMagnitude)
        words.insertionPointColor = PlatformColor(.strong)
        words.isAutomaticQuoteSubstitutionEnabled = false
        words.isAutomaticDashSubstitutionEnabled = false
        words.onClick = { [weak self] in self?.click($0) }
        documentView = words
        drawsBackground = false
        hasVerticalScroller = true
        // Else "always show scroll bars" leaves an empty track beside a short text.
        autohidesScrollers = true
        automaticallyAdjustsContentInsets = false
        NotificationCenter.default.addObserver(
            self, selector: #selector(scrolledByHand), name: NSScrollView.willStartLiveScrollNotification, object: self)
    }
    required init?(coder: NSCoder) { fatalError() }

    @objc private func scrolledByHand() { keeper.follows = false }
    /// A wheel says nothing about live scrolling.
    override func scrollWheel(with event: NSEvent) {
        if event.scrollingDeltaY != 0 { scrolledByHand() }
        super.scrollWheel(with: event)
    }
    override class var isCompatibleWithResponsiveScrolling: Bool { true }

    func undoManager(for view: NSTextView) -> UndoManager? { undo }

    /// The text is at most 640 wide, 24 from the left; its scroller is at the edge of the window.
    override func tile() {
        super.tile()
        let width = max(min(contentSize.width - 2 * Space.edge, Size.content), 1)
        if words.textContainer!.size.width != width {
            words.textContainer!.size = CGSize(width: width, height: .greatestFiniteMagnitude)
            words.textContainerInset = CGSize(width: Space.edge, height: Space.s)
        }
    }

    func show(_ content: SpokenContent, _ actions: SpokenActions) {
        keeper.actions = actions
        let old = keeper.content
        if content == old { return }
        keeper.content = content
        keeper.isFilling = true
        if content.version != old.version || content.growth != old.growth || words.typingAttributes[.font] == nil {
            let attributes = spokenAttributes(content.growth)
            words.textStorage!.fill(content.text, attributes)
            if content.hasTitle { words.textStorage!.setTitle(content.growth) }
            words.typingAttributes = attributes
            undo.removeAllActions()
            if content.version != old.version {
                keeper.follows = true
                words.setSelectedRange(NSRange(location: min(content.cursor, content.text.length), length: 0))
                scroll(toTop: content.place ?? 0, animated: false)
            }
        }
        let isEditable = content.isEditing && !content.isLocked
        words.isEditable = isEditable
        words.isSelectable = isEditable
        if content.focus != old.focus {
            words.window?.makeFirstResponder(words)
            words.setSelectedRange(NSRange(location: min(content.cursor, content.text.length), length: 0))
            words.scrollRangeToVisible(words.selectedRange())
        }
        keeper.isFilling = false
        words.setAccessibilityPlaceholderValue(content.hint)
        if content.text != old.text || content.version != old.version || content.sentences != old.sentences { words.elements = [:] }
        if keeper.changesHint(from: old) { words.needsDisplay = true }
        layout.show(spoken: content.spokenUntil, marked: content.marked)
        if content.asked != old.asked { keeper.follows = true }
        if !content.isEditing, let place = content.place, keeper.follows, place != old.place || content.asked != old.asked {
            follow(place)
        }
    }

    private func line(_ place: Int) -> CGRect {
        let length = words.textStorage!.length
        if length == 0 { return .zero }
        let glyph = layout.glyphIndexForCharacter(at: min(place, length - 1))
        return layout.lineFragmentRect(forGlyphAt: glyph, effectiveRange: nil).offsetBy(dx: 0, dy: words.textContainerOrigin.y)
    }
    private func follow(_ place: Int) {
        let line = line(place), shown = contentView.bounds
        if line.midY < shown.minY + shown.height / 4 || line.midY > shown.minY + shown.height * 3 / 4 {
            scroll(to: line.midY - shown.height / 3, animated: true)
        }
    }
    private func scroll(toTop place: Int, animated: Bool) {
        scroll(to: place == 0 ? 0 : line(place).midY - contentView.bounds.height / 3, animated: animated)
    }
    private func scroll(to y: CGFloat, animated: Bool) {
        let point = CGPoint(x: 0, y: max(min(y, words.frame.height - contentView.bounds.height), 0))
        if animated, !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
            contentView.animator().setBoundsOrigin(point)
        } else {
            contentView.setBoundsOrigin(point)
        }
        reflectScrolledClipView(contentView)
    }

    private func click(_ point: CGPoint) {
        guard !keeper.content.isEditing, !keeper.content.sentences.isEmpty else { return }
        let origin = words.textContainerOrigin
        let place = layout.characterIndex(
            for: CGPoint(x: point.x - origin.x, y: point.y - origin.y), in: words.textContainer!,
            fractionOfDistanceBetweenInsertionPoints: nil)
        keeper.actions.jump(keeper.content.sentences.sentence(at: place))
    }

    func textView(_ textView: NSTextView, shouldChangeTextIn range: NSRange, replacementString: String?) -> Bool {
        if let replacementString, !undo.isUndoing, !undo.isRedoing { keeper.willType(replacementString, at: range) }
        return true
    }
    func textDidChange(_ notification: Notification) {
        if keeper.changesHint(length: words.textStorage!.length) { words.needsDisplay = true }
        tell()
    }
    func textViewDidChangeSelection(_ notification: Notification) { tell() }
    private func tell() {
        if keeper.isFilling || !keeper.content.isEditing { return }
        layout.show(spoken: 0, marked: nil)
        keeper.unmarkTyped(words.textStorage!)
        let cursor = words.selectedRange(), text = words.textStorage!.plain
        if words.textStorage!.needsBreaks(at: cursor.location) {
            keeper.isFilling = true
            words.textStorage!.fill(text, spokenAttributes(keeper.content.growth))
            undo.removeAllActions()
            words.setSelectedRange(cursor)
            keeper.isFilling = false
        }
        keeper.actions.typed(text, cursor.upperBound)
    }
}

final class SpokenTextView: NSTextView {
    var onClick: (CGPoint) -> Void = { _ in }
    var keeper: SpokenText.Keeper?
    /// The sentences that a screen reader has asked for. They have to be held.
    var elements: [Int: SentenceElement] = [:]
    private var kept: NSTextStorage?
    /// A text view does not hold its storage if it was made outside.
    func keepStorage(_ storage: NSTextStorage) { kept = storage }

    override func mouseDown(with event: NSEvent) {
        if isEditable { super.mouseDown(with: event) } else { onClick(convert(event.locationInWindow, from: nil)) }
    }
    /// Only the words, in the page's letters.
    override func paste(_ sender: Any?) { pasteAsPlainText(sender) }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard let keeper, textStorage!.length == 0 else { return }
        let origin = textContainerOrigin, size = CGSize(width: textContainer!.size.width, height: bounds.height - origin.y)
        (keeper.content.hint as NSString).draw(
            with: CGRect(origin: origin, size: size), options: .usesLineFragmentOrigin, attributes: keeper.hintAttributes)
    }

    private var isReading: Bool { keeper?.content.isEditing == false }

    override func accessibilityRole() -> NSAccessibility.Role? { isReading ? .group : super.accessibilityRole() }
    override func accessibilityValue() -> String? { isReading ? nil : super.accessibilityValue() }
    /// While reading: the sentences that are in sight.
    override func accessibilityChildren() -> [Any]? {
        guard let keeper, isReading else { return super.accessibilityChildren() }
        let sentences = keeper.content.sentences
        if sentences.isEmpty { return [] }
        let shown = (enclosingScrollView?.contentView.bounds ?? bounds)
            .offsetBy(dx: -textContainerOrigin.x, dy: -textContainerOrigin.y)
        let glyphs = layoutManager!.glyphRange(forBoundingRect: shown, in: textContainer!)
        let places = layoutManager!.characterRange(forGlyphRange: glyphs, actualGlyphRange: nil)
        let first = sentences.sentence(at: places.location)
        let last = sentences.sentence(at: max(NSMaxRange(places) - 1, places.location))
        return (first...last).map { element($0) }
    }

    private func element(_ sentence: Int) -> SentenceElement {
        if let element = elements[sentence] { return element }
        let element = SentenceElement { [weak self] in self?.keeper?.actions.jump(sentence) }
        element.setAccessibilityRole(.staticText)
        element.setAccessibilityLabel(keeper!.spoken(sentence))
        element.setAccessibilityParent(self)
        element.frame = { [weak self] in self?.frame(of: sentence) ?? .zero }
        elements[sentence] = element
        return element
    }

    /// On the screen.
    private func frame(of sentence: Int) -> CGRect {
        guard let sentences = keeper?.content.sentences, sentences.indices.contains(sentence) else { return .zero }
        let glyphs = layoutManager!.glyphRange(forCharacterRange: NSRange(sentences[sentence]), actualCharacterRange: nil)
        let box = layoutManager!.boundingRect(forGlyphRange: glyphs, in: textContainer!)
        return NSAccessibility.screenRect(fromView: self, rect: box.offsetBy(dx: textContainerOrigin.x, dy: textContainerOrigin.y))
    }
}

/// One sentence, for a screen reader. The system calls it on the main thread.
nonisolated final class SentenceElement: NSAccessibilityElement {
    private let press: @MainActor @Sendable () -> Void
    var frame: @MainActor @Sendable () -> CGRect = { .zero }

    init(_ press: @escaping @MainActor @Sendable () -> Void) {
        self.press = press
        super.init()
        setAccessibilityCustomActions([
            NSAccessibilityCustomAction(name: Words.playFromHere) {
                MainActor.assumeIsolated { press() }
                return true
            }
        ])
    }

    override func accessibilityPerformPress() -> Bool {
        let press = press
        MainActor.assumeIsolated { press() }
        return true
    }
    override func accessibilityFrame() -> NSRect {
        let frame = frame
        return MainActor.assumeIsolated { frame() }
    }
}
#else
extension SpokenText: UIViewRepresentable {
    func makeUIView(context: Context) -> SpokenTextView { SpokenTextView(context.coordinator) }
    func updateUIView(_ view: SpokenTextView, context: Context) { view.show(content, actions) }
}

final class SpokenTextView: UITextView, UITextViewDelegate {
    private let keeper: SpokenText.Keeper
    private let layout = SpokenLayout()
    /// The sentences that a screen reader has asked for.
    private var elements: [Int: SentenceElement] = [:]
    /// Only while reading: else it takes the tap that brings the keyboard.
    private let jumps = UITapGestureRecognizer()
    private var laidOut = CGSize.zero

    init(_ keeper: SpokenText.Keeper) {
        self.keeper = keeper
        let storage = NSTextStorage(), container = NSTextContainer(size: CGSize(width: 0, height: CGFloat.greatestFiniteMagnitude))
        storage.addLayoutManager(layout)
        layout.allowsNonContiguousLayout = true
        layout.addTextContainer(container)
        container.widthTracksTextView = true
        container.lineFragmentPadding = 0
        super.init(frame: .zero, textContainer: container)
        delegate = self
        backgroundColor = .clear
        tintColor = PlatformColor(.strong)
        alwaysBounceVertical = true
        keyboardDismissMode = .interactive
        smartQuotesType = .no
        smartDashesType = .no
        // The hint is drawn anew after a turn of the phone.
        contentMode = .redraw
        jumps.addTarget(self, action: #selector(tap))
        jumps.isEnabled = false
        addGestureRecognizer(jumps)
    }
    required init?(coder: NSCoder) { fatalError() }

    override func layoutSubviews() {
        let side = max((bounds.width - Size.content) / 2, Space.edge)
        if textContainerInset.left != side {
            textContainerInset = UIEdgeInsets(top: Space.s, left: side, bottom: Space.s, right: side)
        }
        super.layoutSubviews()
        // The keyboard or a turn of the phone changes the size: the line with the cursor stays in sight.
        if bounds.size != laidOut {
            laidOut = bounds.size
            if isFirstResponder {
                DispatchQueue.main.async {
                    if let end = self.selectedTextRange?.end { self.scrollRectToVisible(self.caretRect(for: end), animated: false) }
                }
            }
        }
    }

    override func draw(_ rect: CGRect) {
        super.draw(rect)
        guard textStorage.length == 0 else { return }
        let size = CGSize(width: textContainer.size.width, height: bounds.height)
        (keeper.content.hint as NSString).draw(
            with: CGRect(origin: CGPoint(x: textContainerInset.left, y: textContainerInset.top), size: size),
            options: .usesLineFragmentOrigin, attributes: keeper.hintAttributes, context: nil)
    }

    func show(_ content: SpokenContent, _ actions: SpokenActions) {
        keeper.actions = actions
        let old = keeper.content
        if content == old { return }
        keeper.content = content
        keeper.isFilling = true
        jumps.isEnabled = !content.isEditing
        if content.version != old.version || content.growth != old.growth || typingAttributes[.paragraphStyle] == nil {
            let attributes = spokenAttributes(content.growth)
            textStorage.fill(content.text, attributes)
            if content.hasTitle { textStorage.setTitle(content.growth) }
            typingAttributes = attributes
            if content.version != old.version {
                undoManager?.removeAllActions()
                keeper.follows = true
                selectedRange = NSRange(location: min(content.cursor, content.text.length), length: 0)
                let place = content.place ?? 0
                DispatchQueue.main.async { self.scroll(to: place == 0 ? 0 : self.line(place).midY - self.shown.height / 3, animated: false) }
            }
        }
        // Later: a change of the first responder during SwiftUI's update makes it loop for ever.
        // Read-only takes the keyboard away, so that waits too.
        if isFirstResponder && (content.isLocked || !content.isEditing) {
            DispatchQueue.main.async { self.allowTyping() }
        } else {
            allowTyping()
        }
        if content.focus != old.focus { DispatchQueue.main.async { self.takeKeyboard() } }
        keeper.isFilling = false
        if content.text != old.text || content.version != old.version || content.sentences != old.sentences { elements = [:] }
        if content.isEditing != old.isEditing { UIAccessibility.post(notification: .layoutChanged, argument: nil) }
        if keeper.changesHint(from: old) { setNeedsDisplay() }
        layout.show(spoken: content.spokenUntil, marked: content.marked)
        if content.asked != old.asked { keeper.follows = true }
        if !content.isEditing, let place = content.place, keeper.follows, place != old.place || content.asked != old.asked {
            let line = line(place)
            if line.midY < shown.minY + shown.height / 4 || line.midY > shown.minY + shown.height * 3 / 4 {
                scroll(to: line.midY - shown.height / 3, animated: !UIAccessibility.isReduceMotionEnabled)
            }
        }
    }

    /// As the page is now.
    private func allowTyping() {
        let editable = keeper.content.isEditing && !keeper.content.isLocked
        if isEditable != editable { isEditable = editable }
        isSelectable = editable
    }

    /// Unless the page has changed meanwhile.
    private func takeKeyboard() {
        guard window != nil, isEditable, keeper.content.isEditing, !keeper.content.isLocked else { return }
        becomeFirstResponder()
        keeper.isFilling = true
        selectedRange = NSRange(location: min(keeper.content.cursor, textStorage.length), length: 0)
        keeper.isFilling = false
        scrollRangeToVisible(selectedRange)
    }

    private var shown: CGRect { bounds.inset(by: adjustedContentInset) }
    private func line(_ place: Int) -> CGRect {
        if textStorage.length == 0 { return .zero }
        let glyph = layout.glyphIndexForCharacter(at: min(place, textStorage.length - 1))
        return layout.lineFragmentRect(forGlyphAt: glyph, effectiveRange: nil).offsetBy(dx: 0, dy: textContainerInset.top)
    }
    private func scroll(to y: CGFloat, animated: Bool) {
        let most = contentSize.height + adjustedContentInset.bottom - bounds.height
        setContentOffset(CGPoint(x: 0, y: max(min(y, most), -adjustedContentInset.top)), animated: animated)
    }

    @objc private func tap(_ tap: UITapGestureRecognizer) {
        guard !keeper.content.isEditing, !keeper.content.sentences.isEmpty else { return }
        let point = tap.location(in: self)
        let place = layout.characterIndex(
            for: CGPoint(x: point.x - textContainerInset.left, y: point.y - textContainerInset.top), in: textContainer,
            fractionOfDistanceBetweenInsertionPoints: nil)
        keeper.actions.jump(keeper.content.sentences.sentence(at: place))
    }

    func scrollViewWillBeginDragging(_ scrollView: UIScrollView) { keeper.follows = false }
    func textView(_ textView: UITextView, shouldChangeTextIn range: NSRange, replacementText: String) -> Bool {
        if undoManager?.isUndoing != true, undoManager?.isRedoing != true { keeper.willType(replacementText, at: range) }
        return true
    }
    func textViewDidChange(_ textView: UITextView) {
        if keeper.changesHint(length: textStorage.length) { setNeedsDisplay() }
        tell()
    }
    func textViewDidChangeSelection(_ textView: UITextView) { tell() }
    private func tell() {
        if keeper.isFilling || !keeper.content.isEditing { return }
        layout.show(spoken: 0, marked: nil)
        keeper.unmarkTyped(textStorage)
        let cursor = selectedRange, text = textStorage.plain
        if textStorage.needsBreaks(at: cursor.location) {
            keeper.isFilling = true
            textStorage.fill(text, spokenAttributes(keeper.content.growth))
            undoManager?.removeAllActions()
            selectedRange = cursor
            keeper.isFilling = false
        }
        keeper.actions.typed(text, cursor.upperBound)
    }

    // While reading, the view is a list of its sentences, made one by one as they are asked for.
    private var isReading: Bool { !keeper.content.isEditing }

    override var isAccessibilityElement: Bool {
        get { !isReading && super.isAccessibilityElement }
        set { super.isAccessibilityElement = newValue }
    }
    override var accessibilityLabel: String? {
        get { textStorage.length == 0 ? keeper.content.hint : super.accessibilityLabel }
        set { super.accessibilityLabel = newValue }
    }
    override func accessibilityElementCount() -> Int {
        isReading ? keeper.content.sentences.count : super.accessibilityElementCount()
    }
    override func accessibilityElement(at index: Int) -> Any? {
        guard isReading else { return super.accessibilityElement(at: index) }
        guard keeper.content.sentences.indices.contains(index) else { return nil }
        let element = elements[index] ?? element(index)
        let glyphs = layout.glyphRange(forCharacterRange: NSRange(keeper.content.sentences[index]), actualCharacterRange: nil)
        element.accessibilityFrameInContainerSpace = layout.boundingRect(forGlyphRange: glyphs, in: textContainer)
            .offsetBy(dx: textContainerInset.left, dy: textContainerInset.top)
        return element
    }
    override func index(ofAccessibilityElement element: Any) -> Int {
        guard isReading else { return super.index(ofAccessibilityElement: element) }
        return (element as? SentenceElement)?.sentence ?? NSNotFound
    }

    private func element(_ sentence: Int) -> SentenceElement {
        let element = SentenceElement(accessibilityContainer: self)
        element.sentence = sentence
        element.press = { [weak self] in self?.keeper.actions.jump(sentence) }
        element.accessibilityLabel = keeper.spoken(sentence)
        element.accessibilityTraits = .staticText
        element.accessibilityCustomActions = [
            UIAccessibilityCustomAction(name: Words.playFromHere) { [weak element] _ in
                element?.press()
                return true
            }
        ]
        elements[sentence] = element
        return element
    }
}

final class SentenceElement: UIAccessibilityElement {
    var sentence = 0
    var press: () -> Void = {}
    override func accessibilityActivate() -> Bool {
        press()
        return true
    }
}
#endif
