import SwiftUI

struct AboutScreen: View {
    let shell: Shell
    var body: some View { Color.clear }
}

struct TextScreen: View {
    let title: String
    let text: String
    let shell: Shell
    var body: some View { Color.clear }
}

extension TextScreen {
    /// `BokbokTTS.licences` and that of Rubik.
    static var licences: String { fatalError("Task 18") }
}
