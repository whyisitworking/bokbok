import SwiftUI

/// The one notice between the text and the player. Takes no room if there is none.
public struct PageNotice: View {
    let parts: Parts
    public init(_ parts: Parts) { self.parts = parts }
    public var body: some View { Color.clear }
}

