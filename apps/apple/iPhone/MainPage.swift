import Kit
import SwiftUI

/// The one page: the header, the text, a notice if there is one, and the player.
struct MainPage: View {
    @Environment(\.dynamicTypeSize) private var typeSize
    let parts: Parts
    @ObservedObject var shell: Shell
    @State private var isKeyboardUp = false
    /// A text gave way to a new page: the keyboard is wanted as soon as the page is in sight.
    @State private var wantsKeyboard = false

    var body: some View {
        Watch(parts.page.state) { page in
            VStack(spacing: 0) {
                header(page).frame(maxWidth: Size.content)
                PageBody(
                    line: Letters.headlineSmall.lineHeight * Letters.growth(typeSize), below: below(page),
                    isKeyboardUp: isKeyboardUp
                ) {
                    PageText(parts, shell)
                    VStack(spacing: 0) { PageNotice(parts) }
                    PlayerBlock(parts, shell)
                }
            }
            .onChange(of: page.item == nil && page.text.isEmpty && page.opening == nil) { isNew in
                wantsKeyboard = isNew
            }
            .background(
                Navigation(wantsKeyboard: wantsKeyboard && shell.path.isEmpty && page.sheet == nil) {
                    wantsKeyboard = false
                    shell.focus += 1
                })
        }
        .background(Color.surface.ignoresSafeArea())
        .foregroundColor(.ink)
        .onReceive(NotificationCenter.default.publisher(for: UIResponder.keyboardWillShowNotification)) { _ in
            isKeyboardUp = true
        }
        .onReceive(NotificationCenter.default.publisher(for: UIResponder.keyboardWillHideNotification)) { _ in
            isKeyboardUp = false
        }
    }

    /// On an empty page ``PageText`` draws the buttons, and the notice over them, under its words.
    private func below(_ page: PageState) -> CGFloat {
        guard page.isEditing, page.text.isEmpty, page.opening == nil else { return 0 }
        return page.notice == nil ? Size.button : Size.button + Size.button + Space.l
    }

    @ViewBuilder private func header(_ page: PageState) -> some View {
        if let item = page.item, item.isBook {
            PageHeader(item.title, line: Words.chapter(item.chapter + 1, of: page.chapters.count), onBack: parts.page.leaveBook) {
                recent()
                IconButton(.toc, Words.chapters, edge: .trailing) { parts.page.show(.chapters) }
            }
        } else {
            PageHeader(Words.appName) {
                IconButton(.add, Words.newText) { parts.page.newText() }
                recent()
                IconButton(.settings, Words.settings, edge: .trailing) { shell.open(.settings) }
            }
        }
    }

    private func recent() -> some View {
        IconButton(.history, Words.recentTexts) { shell.open(.recent) }
    }
}

/// The text, the notice and the player, from the top. The text takes what the others leave. Where that would be less
/// than three lines, the notice goes; under a keyboard the player goes too.
private struct PageBody: Layout {
    let line: CGFloat
    /// What the text's view holds besides its words.
    let below: CGFloat
    let isKeyboardUp: Bool

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        proposal.replacingUnspecifiedDimensions()
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let free = ProposedViewSize(width: bounds.width, height: nil)
        let notice = subviews[1].sizeThatFits(free).height, player = subviews[2].sizeThatFits(free).height
        let least = Space.s + 3 * line + below
        let showsPlayer = !isKeyboardUp || bounds.height - player >= least
        let showsNotice = !isKeyboardUp && bounds.height - player - notice >= least
        // Without the player, the empty page's buttons would stand on the keyboard.
        let gap = below > 0 && !showsPlayer ? Space.s : 0
        let text = max(bounds.height - (showsPlayer ? player : 0) - (showsNotice ? notice : 0) - gap, 0)
        // What is left out has to be placed too: far below the screen.
        let away = bounds.maxY + 2 * bounds.height
        subviews[0].place(at: bounds.origin, proposal: ProposedViewSize(width: bounds.width, height: text))
        subviews[1].place(at: CGPoint(x: bounds.minX, y: showsNotice ? bounds.minY + text : away), proposal: free)
        subviews[2].place(at: CGPoint(x: bounds.minX, y: showsPlayer ? bounds.maxY - player : away), proposal: free)
    }
}
