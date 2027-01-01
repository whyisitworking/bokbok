import SwiftUI

/// The text of the page, or what stands in its place when it is empty.
public struct PageText: View {
    let parts: Parts
    let shell: Shell
    public init(_ parts: Parts, _ shell: Shell) { (self.parts, self.shell) = (parts, shell) }
    public var body: some View { Color.clear }
}

