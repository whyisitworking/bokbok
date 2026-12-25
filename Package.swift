// swift-tools-version: 6.0
import Foundation
import PackageDescription

// The library of the latest release. scripts/release.sh fills in all three. A checksum of zeros means there is none yet.
let libraryURL = "https://github.com/whyisitworking/bokbok/releases/download/0.1.0/CBokbok.xcframework.zip"
let libraryChecksum = "22a801d395e82f147f5f853fda8af757f145c719884dc1c8901c7a81c465b99a"
// Hash of its sources: 739d7f6b011f9d529b262d2beb1419035286ca9cb98e70b4fb4cae4679728aec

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
