// swift-tools-version: 6.0
import Foundation
import PackageDescription

// The library of the latest release. scripts/release.sh fills in all three. A checksum of zeros means there is none yet.
let libraryURL = "https://github.com/whyisitworking/bokbok/releases/download/0.1.0/CBokbok.xcframework.zip"
let libraryChecksum = "abd2acdf531e904433985ad3937b88e79e3d4e99dde6ee05319e5b2acd302e8e"
// Hash of its sources: e438f132eb33c4f66dba3ecdce8b03a731ee29183b01b476c9677331f1e72b12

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
            linkerSettings: [.linkedFramework("Accelerate")]
        ),
        .testTarget(
            name: "BokbokTests",
            dependencies: ["Bokbok", "CBokbok"],
            path: "swift/Tests/BokbokTests"
        ),
    ]
)
