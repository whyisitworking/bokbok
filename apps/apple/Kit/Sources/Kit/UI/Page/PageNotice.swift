import SwiftUI

/// The one notice between the text and the player. Takes no room if there is none.
public struct PageNotice: View {
    let parts: Parts
    public init(_ parts: Parts) { self.parts = parts }

    public var body: some View {
        Watch(parts.page.state) { page in
            // On an empty page PageText draws it, above its buttons.
            if !page.asksForText { NoticeOfPage(parts: parts) }
        }
    }
}

/// One at a time. "Not English" comes when nothing else is to be told.
struct NoticeOfPage: View {
    let parts: Parts

    var body: some View {
        Watch(parts.page.state) { page in
            Watch(parts.downloads.states) { states in notice(page, states) }
        }
    }

    @ViewBuilder private func notice(_ page: PageState, _ states: [Download: DownloadState]) -> some View {
        switch page.notice {
        case .lastTextInRecent:
            NoticeCard(Words.lastTextInRecent) { LinkButton(Words.undo) { parts.page.acceptNotice() } }.pageColumn()
        case .downloadReady(let voice):
            NoticeCard(Words.ready(voice.readyName)) { LinkButton(Words.useIt) { parts.page.acceptNotice() } }.pageColumn()
        case .downloading(let download):
            switch states[download] {
            case .running(let received, let total):
                NoticeCard(
                    Words.progress(download.title, megabytes(received), megabytes(total)),
                    fraction: total > 0 ? Double(received) / Double(total) : 0
                ) { cancel }
                .pageColumn()
            case .waitingForWifi:
                NoticeCard(Words.startsOnWifi(download.title)) { cancel }.pageColumn()
            case .waiting:
                NoticeCard(Words.isNext(download.title)) { cancel }.pageColumn()
            case .stopped(let received, let total):
                NoticeCard(Words.stopped(download.title, megabytes(received), megabytes(total))) {
                    IconButton(.refresh, Words.tryAgain, edge: .trailing) { parts.page.acceptNotice() }
                }
                .pageColumn()
            case .absent, .noSpace, .ready, nil:
                notEnglish(page)
            }
        case nil:
            notEnglish(page)
        }
    }

    private var cancel: some View {
        IconButton(.close, Words.cancelDownload, edge: .trailing) { parts.page.closeNotice() }
    }

    @ViewBuilder private func notEnglish(_ page: PageState) -> some View {
        if !page.isEnglish { NoticeCard(Words.notEnglish).pageColumn() }
    }
}
