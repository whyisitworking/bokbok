import SwiftUI

/// Files that cannot be used, and a link without its text.
struct FileSheet: View {
    let sheet: Sheet
    let parts: Parts
    let shell: Shell

    var body: some View {
        switch sheet {
        case .onlyLink: problem(Words.linkTitle, Words.linkText, offersFile: false)
        case .noText(let file): problem(Words.noTextTitle, Words.noText(file))
        case .lockedBook: problem(Words.lockedTitle, Words.lockedText)
        case .unreadable(let file): problem(Words.unreadableTitle, Words.unreadable(file))
        default: EmptyView()
        }
    }

    private func problem(_ title: String, _ text: String, offersFile: Bool = true) -> some View {
        SheetFrame(title, onClose: { parts.page.show(nil) }) {
            Text(text).letters(.bodyLarge).fixedSize(horizontal: false, vertical: true)
            if offersFile {
                MainButton(Words.openAnother, icon: .folderOpen) {
                    parts.page.show(nil)
                    shell.openFile()
                }
            }
        }
    }
}
