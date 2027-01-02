import SwiftUI

private let jumpSeconds = 10

/// The bar with its times, the voice, and the buttons. Every control has one place in every state.
public struct PlayerBlock: View {
    let parts: Parts
    let shell: Shell
    public init(_ parts: Parts, _ shell: Shell) { (self.parts, self.shell) = (parts, shell) }

    public var body: some View {
        Watch(parts.page.state) { page in
            Watch(parts.player.state) { player in block(page, player) }
        }
    }

    private func block(_ page: PageState, _ player: PlayerState) -> some View {
        let usable = !player.isLocked && !page.text.allSatisfy(\.isWhitespace)
        return VStack(spacing: Space.s) {
            VStack(spacing: 0) {
                PlaceBar(
                    fraction: player.fraction,
                    spoken: Words.placeSpoken(Words.clock(player.played), of: Words.clock(player.total)),
                    onJump: { fraction in jump { $0.jump(toFraction: fraction) } },
                    onStep: { step in jump { $0.jump(by: step * jumpSeconds) } }
                )
                .disabled(!usable)
                Times(page: page, player: player)
            }
            .frame(minHeight: Size.barBlock, alignment: .top)
            // One row where there is room for it, as in the Mac's window. An iPhone is never that wide inside.
            ViewThatFits(in: .horizontal) {
                oneRow(page, player, usable).frame(minWidth: Size.content)
                twoRows(page, player, usable, gap: Space.l).frame(minWidth: Size.narrow - Space.l - Space.l)
                twoRows(page, player, usable, gap: Space.xs)
            }
        }
        .pageColumn()
        .padding(.bottom, Space.xl)
    }

    private func oneRow(_ page: PageState, _ player: PlayerState, _ usable: Bool) -> some View {
        // Both sides are equally wide, so Play is in the exact middle.
        HStack(spacing: 0) {
            voiceButton(page, player).frame(maxWidth: .infinity, alignment: .leading)
            HStack(spacing: Space.l) {
                speedButton(page, usable).frame(width: Size.target)
                transport(player, usable)
                saveButton(usable)
            }
            // In a stack, so that the side keeps its width when there is no button: else Play moves.
            HStack(spacing: 0) { endButton(page, usable) }.frame(maxWidth: .infinity, alignment: .trailing)
        }
    }

    private func twoRows(_ page: PageState, _ player: PlayerState, _ usable: Bool, gap: CGFloat) -> some View {
        VStack(spacing: Space.s) {
            HStack(spacing: Space.s) {
                voiceButton(page, player).frame(maxWidth: .infinity, alignment: .leading)
                endButton(page, usable)
            }
            .frame(minHeight: Size.target)
            HStack(spacing: gap) {
                speedButton(page, usable).frame(maxWidth: .infinity, alignment: .leading)
                transport(player, usable)
                saveButton(usable, edge: .trailing).frame(maxWidth: .infinity, alignment: .trailing)
            }
        }
    }

    private func voiceButton(_ page: PageState, _ player: PlayerState) -> some View {
        SmallButton(page.voice.title, icon: .arrowDropDown) { parts.page.show(.voices) }
            .accessibilityLabel(Words.voiceButton(page.voice.title))
            .disabled(player.isLocked)
    }

    /// The sleep timer in a book, else the pencil while a text is played or paused.
    @ViewBuilder private func endButton(_ page: PageState, _ usable: Bool) -> some View {
        if page.item?.isBook == true {
            Watch(parts.sleep.state) { sleep in sleepButton(sleep).disabled(!usable) }
        } else if !page.isEditing {
            IconButton(.edit, Words.editText, edge: .trailing) {
                parts.page.edit()
                shell.focus += 1
            }
            .disabled(!usable)
        }
    }

    @ViewBuilder private func sleepButton(_ sleep: Sleep) -> some View {
        let open = { parts.page.show(.sleepTimer) }
        switch sleep {
        case .off:
            IconButton(.bedtime, Words.sleepTimer, edge: .trailing, action: open)
        case .minutes(let left):
            timer(Words.sleepLeft(left), action: open).accessibilityLabel(Words.sleepLeftSpoken(left))
        case .endOfChapter:
            timer(Words.sleepChapterShort, action: open)
                .accessibilityLabel(Words.sleepTimer).accessibilityValue(Words.sleepChapterShort)
        }
    }

    private func timer(_ left: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: Space.s) {
                Symbol.bedtime.image(Size.smallIcon)
                Text(left).letters(.labelLarge).lineLimit(1).minimumScaleFactor(0.5)
            }
            .frame(minWidth: Size.target, minHeight: Size.target, alignment: .trailing)
            .contentShape(Rectangle())
        }
        .partButton(RoundedRectangle(cornerRadius: Corner.small))
    }

    private func speedButton(_ page: PageState, _ usable: Bool) -> some View {
        // A model without a speed speaks at 1.0, whatever was chosen for another one.
        let hasSpeed = page.voice.model.hasSpeed
        let value = Words.speed(hasSpeed ? page.speed : 1)
        return Button { parts.page.show(.speed) } label: {
            Text(value).letters(.titleMedium).lineLimit(1).minimumScaleFactor(0.5)
                .frame(minWidth: Size.target, minHeight: Size.target, alignment: .leading)
                .contentShape(Rectangle())
        }
        .partButton(RoundedRectangle(cornerRadius: Corner.small))
        .accessibilityLabel(Words.speedButton(value))
        .disabled(!usable || !hasSpeed)
    }

    @ViewBuilder private func transport(_ player: PlayerState, _ usable: Bool) -> some View {
        IconButton(.replay10, Words.back10) { jump { $0.jump(by: -jumpSeconds) } }.disabled(!usable)
        PlayButton(isRunning: player.phase.isRunning) {
            // Pausing leaves the text where the person has scrolled to.
            if !parts.player.state.value.phase.isRunning { shell.asked += 1 }
            parts.page.playOrPause()
        }
        .disabled(!usable)
        IconButton(.forward10, Words.forward10) { jump { $0.jump(by: jumpSeconds) } }.disabled(!usable)
    }

    private func saveButton(_ usable: Bool, edge: HorizontalEdge? = nil) -> some View {
        IconButton(.download, Words.saveAudio, edge: edge) { parts.page.show(.save) }.disabled(!usable)
    }

    private func jump(_ how: (any SpeechPlayer) -> Void) {
        shell.asked += 1
        how(parts.player)
    }
}

/// The time played and the total time, or one message in place of the first.
private struct Times: View {
    let page: PageState
    let player: PlayerState

    var body: some View {
        let cause = player.cause.map(words)
        let waiting = player.phase == .gettingReady ? Words.gettingReady : nil
        let speed = page.tellsSpeed ? player.madeIn : nil
        let made = speed.map { Words.made(Int($0.speech.rounded()), in: $0.computing) }
        let message = cause ?? waiting ?? made
        let toldSpeed = cause == nil && waiting == nil && made != nil

        ZStack(alignment: .topLeading) {
            // All messages lie here unseen: if one needs two lines, the line is that high in every state.
            Group {
                HStack(spacing: Space.s) {
                    ZStack(alignment: .topLeading) {
                        line(Words.gettingReady)
                        ForEach([Cause.otherSound, .headphones, .full, .failed], id: \.self) { line(words($0)) }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    line(Words.clock(36_000))
                }
                line(Words.made(59, in: 999))
            }
            .hidden()
            .accessibilityHidden(true)
            HStack(alignment: .top, spacing: Space.s) {
                line(message ?? Words.clock(player.played))
                    .foregroundColor(message == nil ? .faint : .ink)
                    .frame(maxWidth: .infinity, alignment: .leading)
                if !toldSpeed { line(Words.clock(player.total)).foregroundColor(.faint) }
            }
        }
        // A screen reader hears each new message, but not the running times.
        .task(id: message) { if let message { announce(message) } }
    }

    private func line(_ text: String) -> some View {
        Text(text).letters(.labelMedium).fixedSize(horizontal: false, vertical: true)
    }

    private func words(_ cause: Cause) -> String {
        switch cause {
        case .otherSound: Words.pausedOther
        case .headphones: Words.pausedHeadphones
        case .full: Words.pausedFull
        case .failed: Words.pausedFailed
        }
    }

    private func announce(_ words: String) {
        #if os(macOS)
        let app = NSApplication.shared
        NSAccessibility.post(
            element: app.mainWindow ?? app, notification: .announcementRequested,
            userInfo: [.announcement: words, .priority: NSAccessibilityPriorityLevel.high.rawValue])
        #else
        UIAccessibility.post(notification: .announcement, argument: words)
        #endif
    }
}
