import AppKit

/// Lies over a whole window and takes what is dropped there, also over the text, which would put a file's path into it.
/// Clicks go through it.
final class DropView: NSView {
    var files: ([URL]) -> Void = { _ in }
    var text: (String) -> Void = { _ in }

    override init(frame: NSRect) {
        super.init(frame: frame)
        registerForDraggedTypes([.fileURL, .string])
    }
    required init?(coder: NSCoder) { fatalError() }

    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    /// Words that are moved inside the app stay with the view that they come from.
    private func own(_ drag: any NSDraggingInfo) -> NSView? { drag.draggingSource as? NSView }

    override func draggingEntered(_ drag: any NSDraggingInfo) -> NSDragOperation { own(drag)?.draggingEntered(drag) ?? .copy }
    override func draggingUpdated(_ drag: any NSDraggingInfo) -> NSDragOperation { own(drag)?.draggingUpdated(drag) ?? .copy }
    override func draggingExited(_ drag: (any NSDraggingInfo)?) {
        if let drag { own(drag)?.draggingExited(drag) }
    }
    override func prepareForDragOperation(_ drag: any NSDraggingInfo) -> Bool { own(drag)?.prepareForDragOperation(drag) ?? true }
    override func concludeDragOperation(_ drag: (any NSDraggingInfo)?) {
        if let drag { own(drag)?.concludeDragOperation(drag) }
    }

    override func performDragOperation(_ drag: any NSDraggingInfo) -> Bool {
        if let view = own(drag) { return view.performDragOperation(drag) }
        let pasteboard = drag.draggingPasteboard
        let urls = pasteboard.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? []
        if !urls.isEmpty {
            files(urls)
        } else if let words = pasteboard.string(forType: .string) {
            text(words)
        } else {
            return false
        }
        return true
    }
}
