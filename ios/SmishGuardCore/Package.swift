// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SmishGuardCore",
    // macOS is declared so `swift test` runs on the host with no simulator
    // and no code signing. The shipping targets are iOS.
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "SmishGuardCore", targets: ["SmishGuardCore"])
    ],
    targets: [
        .target(name: "SmishGuardCore"),
        .testTarget(name: "SmishGuardCoreTests", dependencies: ["SmishGuardCore"]),
    ]
)
