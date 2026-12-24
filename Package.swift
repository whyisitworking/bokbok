// swift-tools-version: 6.0
import Foundation
import PackageDescription

// The library of the latest release. scripts/release.sh fills in all three. A checksum of zeros means there is none yet.
let libraryURL = "https://github.com/whyisitworking/bokbok/releases/download/0.1.0/CBokbok.xcframework.zip"
let libraryChecksum = "bfda769dc8f0a1399fe02c4f3fb2946ad7c6715d104aa5bdfa20eb9fa95d18ed"
// Hash of its sources: f8d0babcfc02268e21181ad20854b0759354d59182b97e064ff28430bbb62770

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
