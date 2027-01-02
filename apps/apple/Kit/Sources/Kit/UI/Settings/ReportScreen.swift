import SwiftUI

struct ReportScreen: View {
    let parts: Parts
    let shell: Shell
    @State private var draft: ReportDraft

    init(parts: Parts, shell: Shell) {
        (self.parts, self.shell) = (parts, shell)
        #if DEBUG
        _draft = State(initialValue: ReportDraft.ofBoard)
        #else
        _draft = State(initialValue: ReportDraft())
        #endif
    }

    var body: some View {
        if draft.sending == .sent {
            sent
        } else {
            form
        }
    }

    private var sent: some View {
        VStack(alignment: .leading, spacing: 0) {
            PageHeader(Words.report, onBack: shell.settingsBack) {}
            Spacer(minLength: 0)
            Text(Words.reportSent).letters(.titleLarge).padding(.horizontal, Space.edge)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(.bottom, Space.l)
        .frame(maxWidth: Size.content, alignment: .leading)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .foregroundColor(.ink)
        .background(Color.surface)
        .task { announce(Words.reportSent) }
    }

    private var form: some View {
        let played = parts.page.playedText
        return Screen(Words.report, onBack: shell.settingsBack) {
            Tabs(ReportKind.allCases, chosen: draft.kind, title: title) { draft.kind = $0 }
            TextArea(Words.whatHappened, text: $draft.words)
            SwitchRow(
                Words.addText, line: Words.addTextLine,
                isOn: Binding(get: { draft.addText && played != nil }, set: { draft.addText = $0 })
            )
            .disabled(played == nil)
        } bottom: {
            VStack(spacing: Space.l) {
                if draft.sending == .failed { NoticeCard(Words.reportFailed) }
                MainButton(Words.send, icon: .send, action: send)
                    .disabled(draft.words.allSatisfy(\.isWhitespace) || draft.sending == .now)
            }
        }
    }

    private func title(_ kind: ReportKind) -> String {
        switch kind {
        case .wrongSound: Words.reportWrong
        case .harmful: Words.reportHarmful
        case .other: Words.reportOther
        }
    }

    private func send() {
        // A second tap can arrive before the button is drawn as off.
        if draft.sending == .now { return }
        draft.sending = .now
        let report = Report(draft.kind, draft.words, text: draft.addText ? parts.page.playedText : nil)
        Task {
            let isSent = await sendReport(report, to: Parts.reportAddress, version: Parts.version)
            draft.sending = isSent ? .sent : .failed
        }
    }

    private func announce(_ words: String) {
        if #available(iOS 17, macOS 14, *) {
            AccessibilityNotification.Announcement(words).post()
        } else {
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
}

/// What the person has written, and how far the sending is.
struct ReportDraft {
    enum Sending { case notYet, now, sent, failed }
    var kind = ReportKind.wrongSound
    var words = ""
    var addText = false
    var sending = Sending.notYet
    #if DEBUG
    /// What the board's scene begins with.
    static var ofBoard = ReportDraft()
    #endif
}
