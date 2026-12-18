// swift-tools-version:5.9
// Trailtype phase-2 spike: can we apply a fix 2 words behind the cursor, per app,
// via (A) input method, (B) Accessibility, (C) synthetic keystrokes?
import PackageDescription

let package = Package(
    name: "TrailtypeSpike",
    platforms: [.macOS(.v13)],
    products: [
        .executable(name: "ttspike", targets: ["ttspike"]),
        .executable(name: "TrailtypeSpikeIM", targets: ["TrailtypeSpikeIM"]),
    ],
    targets: [
        .target(name: "SpikeCore"),
        .executableTarget(name: "ttspike", dependencies: ["SpikeCore"]),
        .executableTarget(name: "TrailtypeSpikeIM", dependencies: ["SpikeCore"],
                          linkerSettings: [.linkedFramework("InputMethodKit")]),
    ]
)
