// swift-tools-version: 6.2
import PackageDescription

// Everything that the iPhone app and the Mac app share. The apps themselves are in ../Bokbok.xcodeproj.
let package = Package(
    name: "Kit",
    platforms: [.iOS("16.4"), .macOS("13.3")],
    products: [.library(name: "Kit", targets: ["Kit"])],
    dependencies: [.package(url: "https://github.com/whyisitworking/bokbok", exact: "0.3.0")],
    targets: [
        .target(
            name: "Kit",
            dependencies: [.product(name: "Bokbok", package: "bokbok")],
            resources: [
                .process("Resources/Icons.xcassets"), .copy("Resources/samples"), .copy("Resources/Rubik.ttf"),
                .copy("Resources/rubik-licence.txt"),
            ],
            swiftSettings: [.defaultIsolation(MainActor.self)]
        ),
        .testTarget(name: "KitTests", dependencies: ["Kit"], swiftSettings: [.defaultIsolation(MainActor.self)]),
    ],
    swiftLanguageModes: [.v6]
)
