import SwiftUI

struct SettingsScreen: View {
    let parts: Parts
    let shell: Shell

    var body: some View {
        Screen(Words.settings, onBack: shell.back) {
            VStack(spacing: 0) {
                Watch(parts.downloads.states) { states in
                    ListRow(
                        Words.downloadsAndVoices, line: Words.onThisDevice(megabytes(size(states))), lead: .download,
                        action: { shell.open(.downloads) })
                }
                ListRow(
                    Words.advanced, line: parts.hasChatterbox ? EngineName.chatterbox.rawValue : nil, lead: .tune,
                    action: { shell.open(.advanced) })
                if Parts.reportAddress != nil {
                    ListRow(Words.report, line: Words.reportLine, lead: .flag, action: { shell.open(.report) })
                }
                ListRow(Words.about, line: Words.aboutLine, lead: .info, action: { shell.open(.about) })
            }
        } bottom: {
            Text(Words.settingsPrivacy).letters(.bodyMedium).foregroundColor(.faint)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func size(_ states: [Download: DownloadState]) -> Int64 {
        Download.allCases.filter { states[$0] == .ready }.reduce(parts.downloads.picoSize) { $0 + parts.downloads.size($1) }
    }
}

extension Shell {
    /// Nil in the Mac's settings window, whose pages have no way back.
    var settingsBack: (() -> Void)? {
        #if os(macOS)
        nil
        #else
        { self.back() }
        #endif
    }
}
