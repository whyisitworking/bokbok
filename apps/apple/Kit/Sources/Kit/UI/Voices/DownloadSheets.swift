import SwiftUI

struct MobileDataSheet: View {
    let downloads: [Download]
    let voice: Voice?
    let parts: Parts

    var body: some View {
        let total = megabytes(downloads.reduce(0) { $0 + parts.downloads.size($1) })
        SheetFrame(Words.mobileTitle, onClose: { parts.page.show(nil) }) {
            // Two at most: Chatterbox and its voice maker.
            Message(
                downloads.count == 2
                    ? Words.mobileText(downloads[0].title, downloads[1].title, total)
                    : Words.mobileText(downloads.first?.title ?? "", total))
            MainButton(Words.waitForWifi, icon: .wifi) { parts.page.getAnyway(downloads, voice: voice, mobileToo: false) }
            SoftButton(Words.useMobile, icon: .signalCellularAlt) {
                parts.page.getAnyway(downloads, voice: voice, mobileToo: true)
            }
        }
    }
}

struct NoSpaceSheet: View {
    let download: Download
    let needed: Int64
    let free: Int64
    let parts: Parts
    let shell: Shell

    var body: some View {
        // The smallest download, offered if it is not there and fits.
        let small = parts.downloads.size(.nano)
        let offersNano = download != .nano && parts.downloads.states.value[.nano] != .ready && small <= free
        SheetFrame(Words.noSpaceTitle, onClose: { parts.page.show(nil) }) {
            Message(Words.noSpaceText(download.title, megabytes(needed), megabytes(free)))
            MainButton(Words.freeUpSpace) {
                parts.page.show(nil)
                shell.open(.downloads)
            }
            if offersNano {
                SoftButton(Words.get(Download.nano.title, megabytes(small)), icon: .download) {
                    parts.page.show(nil)
                    parts.page.get([.nano], voice: nil)
                }
            }
        }
    }
}

struct DamagedSheet: View {
    let model: Model
    let isMissing: Bool
    let parts: Parts

    var body: some View {
        SheetFrame(Words.damagedTitle(model.title), onClose: { parts.page.show(nil) }) {
            Message(isMissing ? Words.missingText : Words.damagedText)
            if let download = model.download {
                MainButton(Words.getAgain(model.title, megabytes(parts.downloads.size(download))), icon: .download) {
                    let voice = parts.page.state.value.voice
                    parts.page.show(nil)
                    parts.page.get([download], voice: voice)
                }
            }
            SoftButton(Words.useKitten) {
                parts.page.show(nil)
                parts.page.choose(.standard)
            }
        }
    }
}

private struct Message: View {
    let text: String
    init(_ text: String) { self.text = text }
    var body: some View { Text(text).letters(.bodyLarge).fixedSize(horizontal: false, vertical: true) }
}
