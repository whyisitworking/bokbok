// swift-tools-version: 6.0
import Foundation
import PackageDescription

// The library of the latest release. scripts/release.sh fills in all three. A checksum of zeros means there is none yet.
let libraryURL = "https://github.com/whyisitworking/kitten-oxide/releases/download/0.1.0/CKittenOxide.xcframework.zip"
let libraryChecksum = "0000000000000000000000000000000000000000000000000000000000000000"
// Hash of its sources: none

// In a clone, the library that scripts/build-xcframework.sh built comes first.
let localLibrary = "swift/Artifacts/CKittenOxide.xcframework"
let hasLocalLibrary = FileManager.default.fileExists(atPath: "\(Context.packageDirectory)/\(localLibrary)")

let package = Package(
    name: "KittenOxide",
    platforms: [.iOS("16.4"), .macOS("13.3")],
    products: [.library(name: "KittenOxide", targets: ["KittenOxide"])],
    targets: [
        hasLocalLibrary
            ? .binaryTarget(name: "CKittenOxide", path: localLibrary)
            : .binaryTarget(name: "CKittenOxide", url: libraryURL, checksum: libraryChecksum),
        .target(
            name: "KittenOxide",
            dependencies: ["CKittenOxide"],
            path: "swift/Sources/KittenOxide",
            resources: [.process("Resources")],
            linkerSettings: [.linkedFramework("Accelerate")]
        ),
        .testTarget(
            name: "KittenOxideTests",
            dependencies: ["KittenOxide", "CKittenOxide"],
            path: "swift/Tests/KittenOxideTests"
        ),
    ]
)
