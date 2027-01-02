import AppKit
import Kit

private let jumpSeconds = 10
private let space: UInt16 = 49, leftArrow: UInt16 = 123, rightArrow: UInt16 = 124

extension AppDelegate {
    func makeMenu() -> NSMenu {
        let main = NSMenu()
        func menu(_ title: String, _ items: [NSMenuItem]) -> NSMenu {
            let menu = NSMenu(title: title)
            items.forEach(menu.addItem)
            let holder = NSMenuItem()
            holder.submenu = menu
            main.addItem(holder)
            return menu
        }
        /// Without a target, the item goes to whatever has the keyboard.
        func item(
            _ title: String, _ action: Selector?, _ key: String = "", _ modifiers: NSEvent.ModifierFlags = .command,
            target: AnyObject? = nil
        ) -> NSMenuItem {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
            item.keyEquivalentModifierMask = modifiers
            item.target = target
            return item
        }
        func own(_ title: String, _ action: Selector, _ key: String = "", _ modifiers: NSEvent.ModifierFlags = .command)
            -> NSMenuItem
        {
            item(title, action, key, modifiers, target: self)
        }

        let services = item(Words.services, nil)
        services.submenu = NSMenu(title: Words.services)
        NSApp.servicesMenu = services.submenu
        _ = menu(Words.appName, [
            own(Words.aboutBokbok, #selector(showAbout)), .separator(),
            own(Words.settingsMenu, #selector(openSettings), ","), .separator(),
            services, .separator(),
            item(Words.hide, #selector(NSApplication.hide(_:)), "h"),
            item(Words.hideOthers, #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
            item(Words.showAll, #selector(NSApplication.unhideAllApplications(_:))), .separator(),
            item(Words.quitBokbok, #selector(NSApplication.terminate(_:)), "q"),
        ])
        _ = menu(Words.fileMenu, [
            own(Words.newText, #selector(newText), "n"),
            own(Words.openMenu, #selector(openFile), "o"),
            own(Words.saveMenu, #selector(saveAudio), "s"), .separator(),
            item(Words.closeWindow, #selector(NSWindow.performClose(_:)), "w"),
        ])
        _ = menu(Words.editMenu, [
            item(Words.undo, Selector(("undo:")), "z"),
            item(Words.redo, Selector(("redo:")), "z", [.command, .shift]), .separator(),
            item(Words.cut, #selector(NSText.cut(_:)), "x"),
            item(Words.copy, #selector(NSText.copy(_:)), "c"),
            item(Words.paste, #selector(NSText.paste(_:)), "v"),
            item(Words.selectAll, #selector(NSText.selectAll(_:)), "a"),
        ])
        _ = menu(Words.playMenu, [
            own(Words.play, #selector(playOrPause), " ", []),
            own(Words.back10, #selector(jumpBack), String(UnicodeScalar(UInt16(NSLeftArrowFunctionKey))!), []),
            own(Words.forward10, #selector(jumpForward), String(UnicodeScalar(UInt16(NSRightArrowFunctionKey))!), []),
            own(Words.playFromEditor, #selector(playFromEditor), "\r"),
        ])
        NSApp.windowsMenu = menu(Words.windowMenu, [
            item(Words.minimize, #selector(NSWindow.performMiniaturize(_:)), "m"),
            item(Words.zoom, #selector(NSWindow.performZoom(_:))),
        ])
        return main
    }

    /// Space and the arrows belong to a text while it is edited, and the menu would take them from it.
    func watchKeys() {
        NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [unowned self] event in
            // The system calls it on the main thread.
            let isTaken = MainActor.assumeIsolated { take(event) }
            return isTaken ? nil : event
        }
    }

    private func take(_ event: NSEvent) -> Bool {
        let action: Selector
        switch event.keyCode {
        case space: action = #selector(playOrPause)
        case leftArrow: action = #selector(jumpBack)
        case rightArrow: action = #selector(jumpForward)
        default: return false
        }
        guard event.modifierFlags.intersection([.command, .option, .control, .shift]).isEmpty, let window = event.window
        else { return false }
        let focus = window.firstResponder
        // Space presses the control that the keyboard is on. It plays only if the window or the text has the keyboard.
        let isOnControl = event.keyCode == space && focus !== window && !(focus is NSText)
        if !isMainWindow(window) || (focus as? NSText)?.isEditable == true || isOnControl {
            window.sendEvent(event)
            return true
        }
        guard validateMenuItem(NSMenuItem(title: "", action: action, keyEquivalent: "")) else { return false }
        // A held Space does not start and stop again and again.
        if !(event.isARepeat && event.keyCode == space) { perform(action) }
        return true
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        let page = parts.page.state.value, player = parts.player.state.value
        // As the buttons of the page: not on the page of the own voice, and not without a text.
        let isShown = !shell.path.contains(.ownVoice)
        let isUsable = isShown && !player.isLocked && !page.text.allSatisfy(\.isWhitespace)
        let canPlay = isUsable && !hasPopover
        switch item.action {
        case #selector(newText): return !player.isLocked
        case #selector(saveAudio): return isUsable
        case #selector(playOrPause):
            item.title = player.phase.isRunning ? Words.pause : Words.play
            return canPlay
        case #selector(jumpBack), #selector(jumpForward): return canPlay
        case #selector(playFromEditor): return canPlay && page.isEditing && !player.phase.isRunning
        default: return true
        }
    }

    @objc private func showAbout() { showSettings(.about) }
    @objc private func openSettings() { showSettings(.settings) }
    @objc private func openFile() { shell.openFile() }
    @objc private func newText() {
        showMain()
        shell.home()
        parts.page.newText()
        shell.focus += 1
    }
    @objc private func saveAudio() {
        showMain()
        parts.page.show(.save)
    }
    @objc private func playOrPause() {
        // Pausing leaves the text where the person has scrolled to.
        if !parts.player.state.value.phase.isRunning { shell.asked += 1 }
        parts.page.playOrPause()
    }
    @objc private func playFromEditor() { playOrPause() }
    @objc private func jumpBack() { jump(-jumpSeconds) }
    @objc private func jumpForward() { jump(jumpSeconds) }

    private func jump(_ seconds: Int) {
        shell.asked += 1
        parts.player.jump(by: seconds)
    }
}
