import SwiftUI

/// The bar with its times, the voice, and the buttons. Every control has one place in every state.
public struct PlayerBlock: View {
    let parts: Parts
    let shell: Shell
    public init(_ parts: Parts, _ shell: Shell) { (self.parts, self.shell) = (parts, shell) }
    public var body: some View { Color.clear }
}

