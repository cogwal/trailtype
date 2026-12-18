// swift-tools-version:5.9
// Trailtype for macOS: event tap + synthetic-key apply. Decisions come from the
// separate helper process `trailtype-brain` (engine/ crate); build with ./build.sh.
import PackageDescription

let package = Package(
    name: "Trailtype",
    platforms: [.macOS(.v13)],
    products: [.executable(name: "trailtype", targets: ["Trailtype"])],
    targets: [
        .executableTarget(name: "Trailtype"),
    ]
)
