import SwiftUI

struct ChaptersSheet: View {
    let parts: Parts

    var body: some View {
        Watch(parts.page.state) { page in
            let open = page.item?.chapter ?? 0
            ScrollViewReader { scroll in
                SheetFrame(Words.chapters, onClose: { parts.page.show(nil) }) {
                    LazyVStack(spacing: 0) {
                        ForEach(page.chapters.indices, id: \.self) { index in
                            row(page, index, isOpen: index == open)
                        }
                    }
                    // Only when it appears: a chapter that ends while the list is read must not move it.
                    .onAppear { scroll.scrollTo(open, anchor: .center) }
                }
            }
        }
    }

    @ViewBuilder private func row(_ page: PageState, _ index: Int, isOpen: Bool) -> some View {
        let chapter = page.chapters[index]
        let length = Text(Words.minutesShort(estimatedSeconds(chapter.characters, speed: page.speed)))
            .letters(.bodyMedium).foregroundColor(.faint)
        let action = {
            parts.page.openChapter(index)
            parts.page.show(nil)
        }
        if isOpen {
            ListRow(chapter.title, lead: .graphicEq, action: action) { length }.accessibilityAddTraits(.isSelected)
        } else {
            ListRow(title: chapter.title, leadView: Color.clear.frame(width: Size.icon, height: Size.icon), action: action) { length }
        }
    }
}
