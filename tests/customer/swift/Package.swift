// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Customer",
    platforms: [.macOS("13.3")],
    // run.sh puts the files of the release there.
    dependencies: [.package(path: "../KittenOxide")],
    targets: [
        .executableTarget(name: "Customer", dependencies: [.product(name: "KittenOxide", package: "KittenOxide")]),
    ]
)
