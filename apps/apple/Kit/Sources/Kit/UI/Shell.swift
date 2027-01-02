import SwiftUI

public enum Route: Hashable { case recent, settings, downloads, advanced, report, about, licences, privacy, ownVoice }

/// What only the iPhone app or the Mac app can do. They fill in the closures; screens call them.
public final class Shell: ObservableObject {
    /// The pages over the main one. On the Mac only ``Route/ownVoice``, in the place of the text.
    @Published public var path: [Route] = []
    /// The page of settings in the Mac's settings window.
    @Published public var settings = Route.downloads
    /// Rises with every Play and jump, so that the text follows the voice again.
    @Published public var asked = 0
    /// Rises when the pencil was used: the text wants the keyboard.
    @Published public var focus = 0
    /// The system's dialog for a file.
    public var openFile: () -> Void = {}
    /// Nil if the person changed their mind. The iPhone does not ask.
    public var savePlace: (SaveRequest) async -> (any SavePlace)? = { _ in nil }
    public var openSystemSettings: () -> Void = {}
    /// Opens the settings window on the Mac.
    public var showSettings: (Route) -> Void = { _ in }

    public init() {}

    public func open(_ route: Route) {
        #if os(macOS)
        if route != .ownVoice { return showSettings(route) }
        #endif
        if path.last != route { path.append(route) }
    }
    public func back() { _ = path.popLast() }
    public func home() { path = [] }
}

/// A page over the main one, or a page of the settings.
public struct RouteView: View {
    let route: Route
    let parts: Parts
    let shell: Shell
    public init(_ route: Route, _ parts: Parts, _ shell: Shell) { (self.route, self.parts, self.shell) = (route, parts, shell) }

    public var body: some View {
        switch route {
        case .recent: RecentScreen(parts: parts, shell: shell)
        case .settings: SettingsScreen(parts: parts, shell: shell)
        case .downloads: DownloadsScreen(parts: parts, shell: shell)
        case .advanced: AdvancedScreen(parts: parts, shell: shell)
        case .report: ReportScreen(parts: parts, shell: shell)
        case .about: AboutScreen(shell: shell)
        case .licences: TextScreen(title: Words.licences, text: TextScreen.licences, shell: shell)
        case .privacy: TextScreen(title: Words.privacy, text: Words.privacyText, shell: shell)
        case .ownVoice: OwnVoiceScreen(parts: parts, shell: shell)
        }
    }
}

/// The inside of every sheet and popover. Each is a ``SheetFrame`` and closes itself with `parts.page.show(nil)`.
public struct SheetView: View {
    let sheet: Sheet
    let parts: Parts
    let shell: Shell
    public init(_ sheet: Sheet, _ parts: Parts, _ shell: Shell) { (self.sheet, self.parts, self.shell) = (sheet, parts, shell) }

    public var body: some View {
        switch sheet {
        case .voices: VoicesSheet(parts: parts, shell: shell)
        case .mix(let model): MixSheet(model: model, parts: parts)
        case .speed: SpeedSheet(parts: parts)
        case .sleepTimer: SleepSheet(parts: parts)
        case .chapters: ChaptersSheet(parts: parts)
        case .save: SaveSheet(parts: parts, shell: shell)
        case .mobileData(let downloads, let voice): MobileDataSheet(downloads: downloads, voice: voice, parts: parts)
        case .noSpace(let download, let needed, let free):
            NoSpaceSheet(download: download, needed: needed, free: free, parts: parts, shell: shell)
        case .damaged(let model, let isMissing): DamagedSheet(model: model, isMissing: isMissing, parts: parts)
        case .onlyLink, .noText, .lockedBook, .unreadable: FileSheet(sheet: sheet, parts: parts, shell: shell)
        case .deleteDownload, .deleteVoice: DeleteSheet(sheet: sheet, parts: parts)
        case .microphoneOff: MicrophoneSheet(parts: parts, shell: shell)
        }
    }
}
