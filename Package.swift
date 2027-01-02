// swift-tools-version: 6.0
import Foundation
import PackageDescription

// The library of the latest release. scripts/release.sh fills in all three. A checksum of zeros means there is none yet.
let libraryURL = "https://github.com/whyisitworking/bokbok/releases/download/0.2.0/CBokbok.xcframework.zip"
let libraryChecksum = "2b797b0ed6da017a553dfe23147aae874894de82f1737f58b68ce4bbbf29966c"
// Hash of its sources: b018843b8a8ae159480440cc187ac73ab60d4a18769240ac4fdb254edfe620fe

// In a clone, the library that scripts/build-xcframework.sh built comes first.
let localLibrary = "swift/Artifacts/CBokbok.xcframework"
let hasLocalLibrary = FileManager.default.fileExists(atPath: "\(Context.packageDirectory)/\(localLibrary)")

let package = Package(
    name: "Bokbok",
    platforms: [.iOS("16.4"), .macOS("13.3")],
    products: [.library(name: "Bokbok", targets: ["Bokbok"])],
    targets: [
        hasLocalLibrary
            ? .binaryTarget(name: "CBokbok", path: localLibrary)
            : .binaryTarget(name: "CBokbok", url: libraryURL, checksum: libraryChecksum),
        .target(
            name: "Bokbok",
            dependencies: ["CBokbok"],
            path: "swift/Sources/Bokbok",
            resources: [.process("Resources")],
            linkerSettings: [.linkedFramework("Accelerate"), .linkedFramework("Metal")]
        ),
        .testTarget(
            name: "BokbokTests",
            dependencies: ["Bokbok", "CBokbok"],
            path: "swift/Tests/BokbokTests"
        ),
    ]
)
