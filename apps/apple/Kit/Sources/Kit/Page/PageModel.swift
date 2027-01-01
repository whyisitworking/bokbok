import Foundation

/// What the page shows and does. Everything has taken effect when a call returns, but for `openFile` and the two `delete`.
public final class PageModel {
    /// Only this class changes it, and the board.
    public let state: Live<PageState>

    public init(
        library: any Library, shelf: any VoiceShelf, preferences: any Preferences, player: any SpeechPlayer,
        sleep: any SleepTimer, downloads: any Downloads, engines: any Engines, reader: any FileReader, timing: any Timing,
        sampleText: String = Words.sampleText
    ) { fatalError("Task 11") }

    public func newText() { fatalError("Task 11") }
    /// With every change in the text view. `cursor` is a place in the text.
    public func typed(_ text: String, cursor: Int) { fatalError("Task 11") }
    /// The pencil, or a click into the text on the Mac, then with its place. Nil: the sentence that is heard.
    public func edit(at cursor: Int?) { fatalError("Task 11") }
    public func playOrPause() { fatalError("Task 11") }
    public func open(_ id: ItemID) { fatalError("Task 11") }
    /// Pasted or from another app.
    public func openText(_ text: String, playsAtOnce: Bool) { fatalError("Task 11") }
    /// `file` is the app's own copy, and is deleted afterwards.
    public func openFile(_ file: URL, name: String) { fatalError("Task 11") }
    public func openChapter(_ chapter: Int) { fatalError("Task 11") }
    /// From a book back to the last text, or to an empty page.
    public func leaveBook() { fatalError("Task 11") }
    public func choose(_ voice: Voice) { fatalError("Task 11") }
    public func set(speed: Double) { fatalError("Task 11") }
    public func set(options: EngineOptions) { fatalError("Task 11") }
    /// Asks about mobile data if needed. `voice` is offered when it is ready.
    public func get(_ downloads: [Download], voice: Voice?) { fatalError("Task 11") }
    /// The answer to ``Sheet/mobileData(_:_:)``.
    public func getAnyway(_ downloads: [Download], voice: Voice?, mobileToo: Bool) { fatalError("Task 11") }
    public func delete(_ download: Download) async { fatalError("Task 11") }
    public func delete(_ voice: Voice) async { fatalError("Task 11") }
    /// From Recent. The page gets empty if it is open there.
    public func remove(_ id: ItemID) { fatalError("Task 11") }
    public func show(_ sheet: Sheet?) { fatalError("Task 11") }
    public func closeNotice() { fatalError("Task 11") }
    /// "Undo", "Use it" or "Try again".
    public func acceptNotice() { fatalError("Task 11") }
    /// The app goes to the background: store everything now.
    public func store() { fatalError("Task 11") }
    /// What was spoken last from this page, for a report. Nil if it was changed or nothing was played.
    public var playedText: String? { fatalError("Task 11") }
}
