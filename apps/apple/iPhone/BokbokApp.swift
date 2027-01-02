import Kit
import SwiftUI

@main struct BokbokApp: App {
    @UIApplicationDelegateAdaptor private var delegate: AppDelegate

    var body: some Scene {
        WindowGroup {
            if let running = delegate.running { RootView(running: running) } else { Color.surface }
        }
    }
}

/// What the screens are made with.
struct Running {
    let parts: Parts
    let shell: Shell
    /// Where the share extension leaves what it got. Nil with the board's fakes, which must not take it.
    var inbox: Inbox?
    #if DEBUG
    /// Only held, so that the board's fakes live.
    var board: Board?
    #endif
}

final class AppDelegate: NSObject, UIApplicationDelegate {
    /// Made when the first window asks for it. Nil for a screen that the board does not have.
    lazy var running = start()

    private func start() -> Running? {
        #if DEBUG
        if let name = UserDefaults.standard.string(forKey: "screen") {
            guard let board = Board.show(name) else {
                print(Board.scenes.map(\.name).joined(separator: " "))
                return nil
            }
            return connect(Running(parts: board.parts, shell: board.shell, board: board))
        }
        #endif
        let group = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: "group.io.github.whyisitworking.bokbok")
        return connect(Running(parts: .live(), shell: Shell(), inbox: group.map { Inbox($0.appending(path: "Inbox")) }))
    }

    private func connect(_ running: Running) -> Running {
        running.shell.savePlace = { _ in FolderPlace(.documentsDirectory) }
        running.shell.openSystemSettings = {
            if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
        }
        return running
    }
}
