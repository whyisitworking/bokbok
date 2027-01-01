import Kit
import SwiftUI

/// The small sheet that stands over the other app.
struct ShareSheet: View {
    let title: String
    let line: String?
    let close: () -> Void

    var body: some View {
        let shape = UnevenRoundedRectangle(topLeadingRadius: Corner.sheet, topTrailingRadius: Corner.sheet)
        SheetFrame(title, onClose: close) {
            if let line { Text(line).letters(.bodyLarge).fixedSize(horizontal: false, vertical: true) }
        }
        .frame(maxWidth: Size.content)
        .frame(maxWidth: .infinity)
        .background { shape.fill(Color.sheet).ignoresSafeArea(edges: .bottom) }
        .padding(.top, Space.xxl)
        .frame(maxHeight: .infinity, alignment: .bottom)
        .background(Color.scrim.ignoresSafeArea())
    }
}
