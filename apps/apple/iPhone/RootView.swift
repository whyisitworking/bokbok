import Kit
import SwiftUI
import UniformTypeIdentifiers

/// The main page, the pages over it and the sheets, and what comes from outside.
struct RootView: View {
    let running: Running
    @ObservedObject private var shell: Shell

    init(running: Running) { (self.running, shell) = (running, running.shell) }

    private var parts: Parts { running.parts }

    var body: some View {
        NavigationStack(path: $shell.path) {
            MainPage(parts: parts, shell: shell)
                .toolbar(.hidden, for: .navigationBar)
                .navigationDestination(for: Route.self) { route in
                    RouteView(route, parts, shell).toolbar(.hidden, for: .navigationBar)
                }
        }
        .modifier(Sheets(parts: parts, shell: shell, opened: { open($0) }))
        .onOpenURL { url in
            comeHome()
            open(url)
        }
        .onAppear(perform: takeInbox)
        .onReceive(happens(UIApplication.didBecomeActiveNotification)) { _ in takeInbox() }
        .onReceive(happens(UIApplication.didEnterBackgroundNotification)) { _ in parts.page.store() }
        .onReceive(happens(UIApplication.willTerminateNotification)) { _ in parts.page.store() }
    }

    private func happens(_ name: Notification.Name) -> NotificationCenter.Publisher {
        NotificationCenter.default.publisher(for: name)
    }

    /// What arrives is shown on the main page.
    private func comeHome() {
        shell.home()
        // A file that is being saved keeps its sheet, and with it the word of how it ended.
        if !parts.player.state.value.isLocked { parts.page.show(nil) }
    }

    private func takeInbox() {
        let arrived = running.inbox?.take() ?? []
        if arrived.isEmpty { return }
        comeHome()
        for incoming in arrived {
            switch incoming {
            case .text(let text, let playsAtOnce): parts.page.openText(text, playsAtOnce: playsAtOnce)
            case .file(let file, let name): parts.page.openFile(file, name: name)
            }
        }
    }

    private func open(_ url: URL) {
        let name = url.lastPathComponent
        Task {
            if let copy = await copyIn(url) {
                parts.page.openFile(copy, name: name)
            } else {
                parts.page.show(.unreadable(file: name))
            }
        }
    }
}

/// The app's own copy of a file of another one. Coordinated, so that a file of a cloud is fetched first.
@concurrent nonisolated private func copyIn(_ url: URL) async -> URL? {
    let isScoped = url.startAccessingSecurityScopedResource()
    defer { if isScoped { url.stopAccessingSecurityScopedResource() } }
    let copy = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    var refused: NSError?
    var isCopied = false
    NSFileCoordinator().coordinate(readingItemAt: url, error: &refused) { file in
        isCopied = (try? FileManager.default.copyItem(at: file, to: copy)) != nil
    }
    return isCopied ? copy : nil
}

/// The sheet over whichever page is shown, and the system's dialog for a file.
private struct Sheets: ViewModifier {
    let parts: Parts
    let shell: Shell
    let opened: (URL) -> Void
    @ObservedObject private var page: Live<PageState>
    @ObservedObject private var saving: Live<SaveState>
    @State private var isUp = false
    @State private var wantsFile = false
    @State private var picksFile = false
    @State private var screen: CGFloat = 0

    init(parts: Parts, shell: Shell, opened: @escaping (URL) -> Void) {
        (self.parts, self.shell, self.opened) = (parts, shell, opened)
        (page, saving) = (parts.page.state, parts.saver.state)
    }

    /// A file that is being saved keeps its sheet, whatever else is asked for.
    private var isSaving: Bool { if case .making = saving.value { true } else { false } }
    private var sheet: Sheet? { isSaving ? .save : page.value.sheet }

    func body(content: Content) -> some View {
        content
            .background {
                GeometryReader { place in
                    Color.clear
                        .onAppear { screen = place.size.height }
                        .onChange(of: place.size.height) { screen = $0 }
                }
                .ignoresSafeArea()
            }
            .sheet(
                isPresented: Binding(
                    get: { sheet != nil },
                    set: { shown in
                        if shown { return }
                        parts.previews.stop()
                        parts.page.show(nil)
                    }),
                onDismiss: {
                    isUp = false
                    if wantsFile { (wantsFile, picksFile) = (false, true) }
                }
            ) {
                if let sheet {
                    SheetHost(parts: parts, shell: shell, sheet: sheet, isSaving: isSaving, highest: screen - Space.xxl)
                        .onAppear { isUp = true }
                } else {
                    // On its way out: what was there stays.
                    SheetHost(parts: parts, shell: shell, sheet: nil, isSaving: false, highest: screen - Space.xxl)
                }
            }
            .fileImporter(isPresented: $picksFile, allowedContentTypes: [.plainText, .epub, .pdf]) { result in
                if case .success(let url) = result { opened(url) }
            }
            .onAppear {
                // The dialog cannot come up while a sheet is still there.
                shell.openFile = { if isUp { wantsFile = true } else { picksFile = true } }
            }
    }
}
