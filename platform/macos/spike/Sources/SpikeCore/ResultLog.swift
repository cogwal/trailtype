import Foundation

/// Append-only JSONL log of spike attempts. Contains NO typed text: only the
/// app, method, outcome and timing. ~/Library/Logs/Trailtype/spike.jsonl
public enum ResultLog {
    public static var url: URL {
        let dir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/Trailtype", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("spike.jsonl")
    }

    public struct Entry: Codable {
        public var ts: String
        public var app: String
        public var method: String       // "ax" | "keys" | "imk"
        public var outcome: String      // "ok" | "fail" | "unverified" | "corrupt" | "skipped"
        public var reason: String
        public var latencyMs: Double     // trigger scheduled -> edit verified
        public var heldMs: Double?       // how long the user's keys were held
        public var caretKept: Bool?
        public var role: String?

        public init(app: String, method: String, outcome: String, reason: String,
                    latencyMs: Double, heldMs: Double? = nil, caretKept: Bool? = nil, role: String? = nil) {
            self.ts = ISO8601DateFormatter().string(from: Date())
            self.app = app; self.method = method; self.outcome = outcome
            self.reason = reason; self.latencyMs = latencyMs; self.heldMs = heldMs
            self.caretKept = caretKept; self.role = role
        }
    }

    public static func write(_ e: Entry) {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        guard var data = try? enc.encode(e) else { return }
        data.append(0x0A)
        if let h = try? FileHandle(forWritingTo: url) {
            h.seekToEndOfFile(); h.write(data); try? h.close()
        } else {
            try? data.write(to: url)
        }
        FileHandle.standardError.write(
            "[\(e.method)] \(e.app): \(e.outcome) (\(e.reason)) \(String(format: "%.1f", e.latencyMs)) ms\n"
                .data(using: .utf8)!)
    }

    public static func readAll() -> [Entry] {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return [] }
        let dec = JSONDecoder()
        return text.split(separator: "\n").compactMap { try? dec.decode(Entry.self, from: Data($0.utf8)) }
    }
}
