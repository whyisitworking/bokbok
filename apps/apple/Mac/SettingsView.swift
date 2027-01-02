import Kit
import SwiftUI

/// The inside of the settings window: the pages at the left, one of them at the right.
struct SettingsView: View {
    let parts: Parts
    @ObservedObject var shell: Shell
    /// The sheet on show was asked for here.
    @ObservedObject var isAsking: Live<Bool>

    var body: some View {
        HStack(spacing: 0) {
            VStack(spacing: 0) {
                // The traffic lights.
                Color.clear.frame(height: Size.topBar)
                row(.downloads, Words.downloadsAndVoices, .download)
                row(.advanced, Words.advanced, .tune)
                if Parts.reportAddress != nil { row(.report, Words.report, .flag) }
                row(.about, Words.about, .info)
                Spacer(minLength: 0)
            }
            .padding([.horizontal, .bottom], Space.s)
            .frame(width: Size.sidebar)
            .background(Color.container)
            // A new page begins at its top.
            RouteView(shell.settings, parts, shell).id(shell.settings)
        }
        .overlay {
            Watch(parts.page.state) { page in
                Popovers(sheet: isAsking.value ? page.sheet : nil, parts: parts, shell: shell)
            }
        }
    }

    private func row(_ route: Route, _ title: String, _ symbol: Symbol) -> some View {
        // Licences and Privacy are pages of About.
        let isOpen = shell.settings == route || route == .about && [.licences, .privacy].contains(shell.settings)
        let shape = RoundedRectangle(cornerRadius: Corner.notice)
        return Button { shell.settings = route } label: {
            HStack(spacing: Space.m) {
                symbol.image()
                Text(title).letters(.bodyLarge).frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, Space.m)
            .frame(minHeight: Size.row)
            .foregroundColor(isOpen ? .onPale : .ink)
            .background(isOpen ? Color.pale : .clear, in: shape)
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(isOpen ? .isSelected : [])
    }
}
