import Bokbok
import SwiftUI

struct AboutScreen: View {
    @Environment(\.openURL) private var openURL
    let shell: Shell

    var body: some View {
        Screen(Words.about, onBack: shell.settingsBack) {
            Text(Words.version(Parts.version)).letters(.titleLarge)
            Text(Words.engines).letters(.bodyLarge).fixedSize(horizontal: false, vertical: true)
            VStack(spacing: 0) {
                ListRow(Words.licences, action: { shell.open(.licences) })
                ListRow(Words.privacy, action: { shell.open(.privacy) })
                ListRow(Words.sourceCode, action: { openURL(Parts.source) })
            }
        }
    }
}

struct TextScreen: View {
    let title: String
    let text: String
    let shell: Shell

    var body: some View {
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        Screen(title, onBack: shell.settingsBack) {
            // Line by line: the licences are too long to be laid out in one piece.
            LazyVStack(alignment: .leading, spacing: 0) {
                ForEach(lines.indices, id: \.self) { i in
                    // An empty line keeps its height.
                    Text(lines[i].isEmpty ? " " : String(lines[i])).letters(.bodyMedium)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }
}

extension TextScreen {
    /// `BokbokTTS.licences` and that of Rubik.
    static var licences: String {
        let rubik = Bundle.module.url(forResource: "rubik-licence", withExtension: "txt")!
        // Part of the app: it cannot fail to be read.
        return BokbokTTS.licences + "\n\n" + (try! String(contentsOf: rubik, encoding: .utf8))
    }
}
