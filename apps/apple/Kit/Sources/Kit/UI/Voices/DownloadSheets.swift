import SwiftUI

struct MobileDataSheet: View {
    let downloads: [Download]
    let voice: Voice?
    let parts: Parts
    var body: some View { Color.clear }
}

struct NoSpaceSheet: View {
    let download: Download
    let needed: Int64
    let free: Int64
    let parts: Parts
    let shell: Shell
    var body: some View { Color.clear }
}

struct DamagedSheet: View {
    let model: Model
    let isMissing: Bool
    let parts: Parts
    var body: some View { Color.clear }
}

