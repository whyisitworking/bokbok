import Kit
import SwiftUI

/// The inside of the system's sheet: as high as what is in it.
struct SheetHost: View {
    let parts: Parts
    let shell: Shell
    /// Nil while the sheet goes away.
    let sheet: Sheet?
    let isSaving: Bool
    let highest: CGFloat
    @State private var last: Sheet?
    @State private var height = Size.topBar

    var body: some View {
        FitsContent(measured: { height = $0 }) {
            VStack(spacing: 0) {
                if let shown = sheet ?? last { SheetView(shown, parts, shell) }
            }
        }
        .frame(maxHeight: .infinity, alignment: .top)
        .onAppear { last = sheet }
        .onChange(of: sheet) { if let new = $0 { last = new } }
        .presentationDetents([.height(max(min(height, highest), Size.topBar))])
        .presentationDragIndicator(.hidden)
        .presentationCornerRadius(Corner.sheet)
        .presentationBackground(Color.sheet)
        .interactiveDismissDisabled(isSaving)
    }
}

/// Gives its one view the room that there is, and tells how high that view would like to be.
private struct FitsContent: Layout {
    let measured: @MainActor @Sendable (CGFloat) -> Void

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let wanted = subviews[0].sizeThatFits(ProposedViewSize(width: proposal.width, height: nil))
        return CGSize(width: wanted.width, height: min(wanted.height, proposal.height ?? wanted.height))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let height = subviews[0].sizeThatFits(ProposedViewSize(width: bounds.width, height: nil)).height
        // Not during the layout itself.
        Task { @MainActor [measured] in measured(height) }
        subviews[0].place(at: bounds.origin, proposal: ProposedViewSize(bounds.size))
    }
}
