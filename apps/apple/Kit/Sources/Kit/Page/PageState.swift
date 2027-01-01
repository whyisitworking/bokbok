import Foundation

nonisolated public enum Notice: Equatable, Sendable {
    case lastTextInRecent
    /// Waiting, running or stopped, as ``Downloads/states`` says.
    case downloading(Download)
    /// The voice is the one that was marked in the list, or the first of the model.
    case downloadReady(Voice)
}

/// What lies over the page: a sheet on the iPhone, a popover on the Mac.
nonisolated public enum Sheet: Equatable, Sendable {
    case voices, mix(Model), speed, sleepTimer, chapters, save
    /// The voice is marked for ``Notice/downloadReady(_:)``.
    case mobileData([Download], Voice?)
    case noSpace(Download, needed: Int64, free: Int64)
    case damaged(Model, isMissing: Bool)
    case onlyLink, noText(file: String), lockedBook, unreadable(file: String)
    case deleteDownload(Download), deleteVoice(Voice)
    case microphoneOff
}

nonisolated public struct PageState: Equatable, Sendable {
    /// Nil on a new, empty page.
    public var item: Item?
    public var text = ""
    /// Rises when a text is put on the page that was not typed there: the text view takes it over then, and only then.
    public var version = 0
    /// Where the cursor goes when `version` or `isEditing` changes.
    public var cursor = 0
    /// The text can be typed in. Otherwise a tap on a sentence jumps there.
    public var isEditing = true
    public var chapters: [ChapterInfo] = []
    public var voice = Voice.standard
    public var speed = 1.0
    public var isEnglish = true
    public var notice: Notice?
    public var sheet: Sheet?
    /// The name of a file that is being read.
    public var opening: String?
    /// Whether the player shows ``PlayerState/madeIn`` now.
    public var tellsSpeed = false
    public init() {}
}
