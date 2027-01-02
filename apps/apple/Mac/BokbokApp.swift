import Kit
import SwiftUI
import UniformTypeIdentifiers

@main enum BokbokApp {
    static func main() {
        let delegate = AppDelegate()
        // The application does not hold its delegate.
        NSApplication.shared.delegate = delegate
        withExtendedLifetime(delegate) { NSApplication.shared.run() }
    }
}

/// The windows and all that only the Mac app can do. AppKit's windows, as closing one must only hide the page.
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuItemValidation {
    /// The real app, or in a debug build with `-screen Name` that screen of the board. Made once, when first needed.
    private lazy var app = makeApp()
    var parts: Parts { app.parts }
    var shell: Shell { app.shell }
    /// The sheet on show was asked for in the settings window.
    private let sheetInSettings = Live(false)
    private var isMade = false
    private var isAskingToQuit = false

    private lazy var mainWindow = makeWindow(Words.appName, MainView(parts: parts, shell: shell, inSettings: sheetInSettings))
    private lazy var settingsWindow = makeWindow(
        Words.settings, SettingsView(parts: parts, shell: shell, isAsking: sheetInSettings))

    private func makeApp() -> (parts: Parts, shell: Shell) {
        var made: (parts: Parts, shell: Shell)?
        #if DEBUG
        if let name = UserDefaults.standard.string(forKey: "screen") {
            if let board = Board.show(name) {
                made = (board.parts, board.shell)
                self.board = board
            } else {
                print(Board.scenes.map(\.name).joined(separator: " "))
                exit(1)
            }
        }
        #endif
        let (parts, shell) = made ?? (Parts.live(), Shell())
        shell.openFile = { [unowned self] in chooseFile() }
        shell.savePlace = { [unowned self] in await chooseSavePlace($0) }
        shell.openSystemSettings = {
            NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!)
        }
        shell.showSettings = { [unowned self] in showSettings($0) }
        isMade = true
        return (parts, shell)
    }

    #if DEBUG
    /// Only held.
    private var board: Board?
    #endif

    // MARK: - The app

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.mainMenu = makeMenu()
        watchSheets()
        watchKeys()
        mainWindow.makeKeyAndOrderFront(nil)
        // So that Space plays: the text takes the keyboard with a click.
        mainWindow.makeFirstResponder(nil)
        NSApp.servicesProvider = self
        #if DEBUG
        if UserDefaults.standard.string(forKey: "screen") == "MacSettings" { showSettings(shell.settings) }
        #endif
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        // A minimised window comes back by itself.
        if !mainWindow.isVisible && !mainWindow.isMiniaturized { mainWindow.makeKeyAndOrderFront(nil) }
        return true
    }

    func applicationDidResignActive(_ notification: Notification) {
        if isMade { parts.page.store() }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let isSaving = if case .making = parts.saver.state.value { true } else { false }
        let isMakingVoice =
            switch parts.own.step.value {
            // It shows the downloads only after "Make my voice".
            case .making, .downloading: true
            default: false
            }
        if !isSaving && !isMakingVoice { return .terminateNow }
        if isAskingToQuit { return .terminateCancel }
        isAskingToQuit = true
        let alert = NSAlert()
        alert.messageText = Words.quitTitle
        alert.informativeText = isSaving ? Words.quitWhileSaving : Words.quitWhileMaking
        alert.addButton(withTitle: Words.quit)
        alert.addButton(withTitle: Words.cancel)
        showMain()
        alert.beginSheetModal(for: mainWindow) { [unowned self] response in
            isAskingToQuit = false
            NSApp.reply(toApplicationShouldTerminate: response == .alertFirstButtonReturn)
        }
        return .terminateLater
    }

    func applicationWillTerminate(_ notification: Notification) { parts.page.store() }

    // MARK: - Windows

    private func makeWindow(_ title: String, _ content: some View) -> NSWindow {
        let window = NSWindow(
            contentRect: CGRect(origin: .zero, size: Size.window),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView], backing: .buffered,
            defer: false)
        window.title = title
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.titlebarSeparatorStyle = .none
        // An empty one makes the title bar higher, so that the traffic lights stand in the sidebar's first row.
        window.toolbar = NSToolbar()
        window.toolbarStyle = .unified
        window.isReleasedWhenClosed = false
        window.isRestorable = false
        window.delegate = self
        let page = NSHostingView(rootView: content)
        // The window's size is the person's, not the content's.
        page.sizingOptions = []
        // The content reaches under the title bar. Else its scroll views would too, and take the clicks at the top.
        page.safeAreaRegions = []
        let drop = DropView()
        drop.files = { [unowned self] in open($0) }
        drop.text = { [unowned self] in openText($0, playsAtOnce: false) }
        let all = NSView()
        for view in [page, drop] {
            view.frame = all.bounds
            view.autoresizingMask = [.width, .height]
            all.addSubview(view)
        }
        window.contentView = all
        window.contentMinSize = Size.smallestWindow
        window.setContentSize(Size.window)
        window.center()
        return window
    }

    func showMain() {
        if !NSApp.isActive { NSApp.activate(ignoringOtherApps: true) }
        mainWindow.makeKeyAndOrderFront(nil)
    }

    func showSettings(_ route: Route) {
        switch route {
        case .settings, .recent, .ownVoice: break
        default: shell.settings = route
        }
        settingsWindow.makeKeyAndOrderFront(nil)
    }

    func isMainWindow(_ window: NSWindow) -> Bool { window === mainWindow }
    /// A popover lies over the main window.
    var hasPopover: Bool { parts.page.state.value.sheet != nil && !sheetInSettings.value }

    func windowWillClose(_ notification: Notification) {
        let window = notification.object as? NSWindow
        if window === mainWindow {
            if parts.player.state.value.phase.isRunning { parts.player.pause(nil) }
            parts.previews.stop()
            // The page stays in the closed window: nothing records unseen.
            if case .recording = parts.own.step.value { parts.own.stop() }
        } else if window === settingsWindow && sheetInSettings.value {
            parts.page.show(nil)
        }
    }

    private func watchSheets() {
        var last = parts.page.state.value.sheet
        parts.page.state.watch { [unowned self] page in
            if page.sheet == last { return }
            last = page.sheet
            if page.sheet == nil { return sheetInSettings.set(false) }
            let canBeThere =
                switch page.sheet {
                case .deleteDownload, .deleteVoice, .mobileData, .noSpace: true
                default: false
                }
            sheetInSettings.set(canBeThere && settingsWindow.isKeyWindow)
            // Keys no longer type into the text below.
            if !sheetInSettings.value { mainWindow.makeFirstResponder(nil) }
        }
    }

    // MARK: - Texts and files from outside

    private func chooseFile() {
        showMain()
        if mainWindow.attachedSheet != nil { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.plainText, .epub, .pdf]
        panel.beginSheetModal(for: mainWindow) { [unowned self] response in
            if response == .OK { open(panel.urls) }
        }
    }

    /// For what comes from outside: the page, with nothing over it. A file that is being saved keeps its popover.
    private func showPage() {
        showMain()
        shell.home()
        if !parts.player.state.value.isLocked { parts.page.show(nil) }
    }

    /// From the panel, a drop, the Dock or Finder.
    func open(_ files: [URL]) {
        showPage()
        for file in files {
            Task {
                let name = file.lastPathComponent
                if let copy = await ownCopy(file) {
                    parts.page.openFile(copy, name: name)
                } else {
                    parts.page.show(.unreadable(file: name))
                }
            }
        }
    }

    func application(_ application: NSApplication, open urls: [URL]) { open(urls.filter(\.isFileURL)) }

    private func openText(_ text: String, playsAtOnce: Bool) {
        showPage()
        if playsAtOnce { shell.asked += 1 }
        parts.page.openText(text, playsAtOnce: playsAtOnce)
    }

    /// The service "Speak with Bokbok" of the Info.plist.
    @objc func speak(_ pasteboard: NSPasteboard, userData: String?, error: AutoreleasingUnsafeMutablePointer<NSString?>) {
        if let text = pasteboard.string(forType: .string) { openText(text, playsAtOnce: true) }
    }

    // MARK: - Saving

    private func chooseSavePlace(_ request: SaveRequest) async -> (any SavePlace)? {
        showMain()
        if mainWindow.attachedSheet != nil { return nil }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = cleanFileName(request.name)
        panel.allowedContentTypes = [request.m4a ? .mpeg4Audio : .wav]
        guard await panel.beginSheetModal(for: mainWindow) == .OK, let audio = panel.url else { return nil }
        // The panel has asked about the audio only.
        let captions = audio.deletingPathExtension().appendingPathExtension("srt")
        if request.captions && FileManager.default.fileExists(atPath: captions.path) {
            let alert = NSAlert()
            alert.messageText = Words.replaceCaptions(captions.lastPathComponent)
            alert.addButton(withTitle: Words.replace)
            alert.addButton(withTitle: Words.cancel)
            panel.orderOut(nil)
            if await alert.beginSheetModal(for: mainWindow) != .alertFirstButtonReturn { return nil }
        }
        return ChosenPlace(audio)
    }
}

/// The page takes a file and deletes it afterwards, so it gets a copy. Nil if it cannot be read.
@concurrent nonisolated private func ownCopy(_ file: URL) async -> URL? {
    let isScoped = file.startAccessingSecurityScopedResource()
    defer { if isScoped { file.stopAccessingSecurityScopedResource() } }
    let files = FileManager.default
    var isFolder: ObjCBool = false
    guard files.fileExists(atPath: file.path, isDirectory: &isFolder), !isFolder.boolValue else { return nil }
    let folder = files.temporaryDirectory.appending(path: "open-\(UUID().uuidString)")
    let copy = folder.appending(path: file.lastPathComponent)
    do {
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        try files.copyItem(at: file, to: copy)
        return copy
    } catch {
        try? files.removeItem(at: folder)
        return nil
    }
}
