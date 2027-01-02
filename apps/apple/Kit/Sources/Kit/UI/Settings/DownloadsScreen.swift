import SwiftUI

struct DownloadsScreen: View {
    let parts: Parts
    let shell: Shell

    var body: some View {
        Screen(Words.downloadsAndVoices, onBack: shell.settingsBack) {
            // The heading of the voices stands closer to the list than the parts of a page do.
            VStack(alignment: .leading, spacing: Space.s) {
                // While a file is saved, the page takes no new download and deletes nothing.
                Watch(parts.player.state) { player in
                    VStack(spacing: 0) {
                        ListRow(Model.pico.title, line: Words.mbInApp(megabytes(parts.downloads.picoSize)))
                        Watch(parts.downloads.states) { states in
                            VStack(spacing: 0) {
                                ForEach(Download.allCases, id: \.self) { row($0, states[$0] ?? .absent, isLocked: player.isLocked) }
                            }
                        }
                    }
                }
                Watch(parts.shelf.voices) { voices in
                    if !voices.isEmpty {
                        Watch(parts.player.state) { yourVoices(voices, isLocked: $0.isLocked) }
                    }
                }
            }
        }
    }

    private func row(_ download: Download, _ state: DownloadState, isLocked: Bool) -> some View {
        VStack(spacing: 0) {
            ListRow(download.title, line: line(download, state), end: {
                switch state {
                case .ready:
                    IconButton(.delete, Words.delete(download.title), edge: .trailing) {
                        parts.page.show(.deleteDownload(download))
                    }
                    .disabled(isLocked)
                case .waitingForWifi, .waiting, .running:
                    IconButton(.close, Words.cancelDownload, edge: .trailing) { parts.downloads.cancel(download) }
                case .absent, .stopped, .noSpace:
                    IconButton(.download, Words.get(download), edge: .trailing) { parts.page.get([download], voice: nil) }
                        .disabled(isLocked)
                }
            })
            if case .running(let received, let total) = state {
                ProgressLine(total > 0 ? Double(received) / Double(total) : 0).padding(.bottom, Space.s)
            }
        }
    }

    private func line(_ download: Download, _ state: DownloadState) -> String {
        switch state {
        case .waitingForWifi: Words.startsOnWifi(download.title)
        case .waiting: Words.isNext(download.title)
        case .stopped(let received, let total): Words.stopped(download.title, megabytes(received), megabytes(total))
        case .noSpace(let needed, let free): Words.noSpaceText(download.title, megabytes(needed), megabytes(free))
        case .absent, .running, .ready: Words.mb(megabytes(parts.downloads.size(download)))
        }
    }

    private func yourVoices(_ voices: [Voice], isLocked: Bool) -> some View {
        VStack(alignment: .leading, spacing: Space.s) {
            Text(Words.yourVoices).letters(.titleMedium).accessibilityAddTraits(.isHeader)
            VStack(spacing: 0) {
                ForEach(voices, id: \.key) { voice in
                    ListRow(voice.label, line: voice.isOwn ? Words.madeHere : Words.mixLine(voice.model.title), end: {
                        IconButton(.delete, Words.deleteVoice(voice.label), edge: .trailing) {
                            parts.page.show(.deleteVoice(voice))
                        }
                        .disabled(isLocked)
                    })
                }
            }
        }
    }
}
