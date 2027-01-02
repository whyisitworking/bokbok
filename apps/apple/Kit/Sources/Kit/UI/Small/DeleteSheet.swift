import SwiftUI

struct DeleteSheet: View {
    let sheet: Sheet
    let parts: Parts

    var body: some View {
        switch sheet {
        case .deleteDownload(let download):
            let size = megabytes(parts.downloads.size(download))
            let other: Download? = switch download {
            case .chatterbox: .turbo
            case .turbo: .chatterbox
            default: nil
            }
            // Only the last Chatterbox leaves the own voices without one.
            let isLast = other.map { parts.downloads.states.value[$0] != .ready } ?? false
            let own = isLast ? parts.shelf.voices.value.first(where: \.isOwn) : nil
            ask(
                Words.deleteTitle(download.title),
                own.map { Words.deleteChatterboxText($0.label, size) } ?? Words.deleteEngineText(size)
            ) { await parts.page.delete(download) }
        case .deleteVoice(let voice):
            ask(Words.deleteVoiceTitle(voice.label), Words.deleteVoiceText) { await parts.page.delete(voice) }
        default:
            EmptyView()
        }
    }

    private func ask(_ title: String, _ text: String, delete: @escaping () async -> Void) -> some View {
        SheetFrame(title, onClose: { parts.page.show(nil) }) {
            Text(text).letters(.bodyLarge).fixedSize(horizontal: false, vertical: true)
            MainButton(Words.delete, icon: .delete) {
                parts.page.show(nil)
                Task { await delete() }
            }
            SoftButton(Words.keep) { parts.page.show(nil) }
        }
    }
}
