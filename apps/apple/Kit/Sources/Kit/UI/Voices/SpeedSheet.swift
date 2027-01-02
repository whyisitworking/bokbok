import SwiftUI

struct SpeedSheet: View {
    let parts: Parts
    @ObservedObject private var page: Live<PageState>
    /// Where the finger holds the slider. Nil: the page's speed is shown.
    @State private var held: Double?
    @GestureState private var isTouched = false

    init(parts: Parts) {
        self.parts = parts
        page = parts.page.state
    }

    var body: some View {
        let shown = held ?? page.value.speed
        SheetFrame(Words.speed, onClose: { parts.page.show(nil) }) {
            Text(Words.speed(shown)).letters(.titleLarge)
        } content: {
            ValueSlider(
                Words.speed,
                value: Binding(get: { shown }, set: {
                    held = $0
                    // A screen reader or a key changes it without a finger that could be lifted.
                    if !isTouched { apply() }
                }),
                in: 0.7...2, step: 0.1, spoken: Words.speed(shown)
            )
            // The speech is made anew for another speed, so only the place where the finger is lifted counts.
            .simultaneousGesture(DragGesture(minimumDistance: 0).updating($isTouched) { _, touched, _ in touched = true })
            .onChange(of: isTouched) { if !$0 { apply() } }
            Tabs([0.8, 1, 1.2, 1.5, 2], chosen: shown, title: { Words.speed($0) }) {
                held = $0
                apply()
            }
        }
    }

    private func apply() {
        guard let speed = held else { return }
        held = nil
        if speed != page.value.speed { parts.page.set(speed: speed) }
    }
}
