// swift-tools-version: 6.0
import Foundation
import PackageDescription

// The library of the latest release. scripts/release.sh fills in all three. A checksum of zeros means there is none yet.
let libraryURL = "https://github.com/whyisitworking/bokbok/releases/download/0.3.0/CBokbok.xcframework.zip"
let libraryChecksum = "3827534c44207e109370ee7fe620d88b00f3c4c79ef94843698d5d7132a2ba7a"
// Hash of its sources: 3023ca894abd9e6833e690f69c71ae38581277668e54b2b0a87795983b9a883e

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
