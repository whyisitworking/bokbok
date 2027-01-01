import SwiftUI

struct SleepSheet: View {
    let parts: Parts

    var body: some View {
        Watch(parts.sleep.state) { sleep in
            SheetFrame(Words.sleepTimer, onClose: { parts.page.show(nil) }) {
                VStack(spacing: 0) {
                    row(Words.off, .off, sleep)
                    row(Words.minutes15, .minutes(15), sleep)
                    row(Words.minutes30, .minutes(30), sleep)
                    row(Words.endOfChapter, .endOfChapter, sleep)
                }
            }
        }
    }

    @ViewBuilder private func row(_ name: String, _ choice: Sleep, _ sleep: Sleep) -> some View {
        // A running timer only knows what is left: the check is on the shortest choice that holds it.
        let chosen: Sleep =
            switch sleep {
            case .minutes(let left): .minutes(left <= 15 ? 15 : 30)
            default: sleep
            }
        let action = {
            parts.sleep.set(choice)
            parts.page.show(nil)
        }
        if choice == chosen {
            ListRow(name, lead: .check, action: action)
        } else {
            ListRow(title: name, leadView: Color.clear.frame(width: Size.icon, height: Size.icon), action: action)
        }
    }
}
