import SwiftUI

struct AdvancedScreen: View {
    let parts: Parts
    let shell: Shell

    var body: some View {
        Screen(Words.advanced, onBack: shell.settingsBack) {
            if parts.hasChatterbox {
                // While a file is saved, the page takes no change.
                Watch(parts.player.state) { player in
                    Watch(parts.preferences.choices) { chatterbox($0.options) }.disabled(player.isLocked)
                }
            } else {
                Text(Words.tooOld).letters(.bodyMedium).foregroundColor(.faint)
            }
        } bottom: {
            Watch(parts.player.state) { player in
                SoftButton(Words.defaults) { parts.page.set(options: EngineOptions()) }.disabled(player.isLocked)
            }
        }
    }

    private func chatterbox(_ options: EngineOptions) -> some View {
        VStack(alignment: .leading, spacing: Space.s) {
            Text(EngineName.chatterbox.rawValue).letters(.titleMedium).accessibilityAddTraits(.isHeader)
            Tabs(Method.allCases, chosen: options.method, title: title) { method in
                change(options) { $0.method = method }
            }
            Text(Words.methodLine).letters(.bodyMedium).foregroundColor(.faint)
                .fixedSize(horizontal: false, vertical: true)
            SwitchRow(
                Words.watermark, line: Words.watermarkLine,
                isOn: Binding(get: { options.watermark }, set: { on in change(options) { $0.watermark = on } }))
        }
    }

    private func title(_ method: Method) -> String {
        switch method {
        case .fast: Words.methodFast
        case .balanced: Words.methodBalanced
        case .original: Words.methodOriginal
        }
    }

    private func change(_ options: EngineOptions, _ edit: (inout EngineOptions) -> Void) {
        var new = options
        edit(&new)
        parts.page.set(options: new)
    }
}
