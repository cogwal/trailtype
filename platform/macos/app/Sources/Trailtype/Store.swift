import Foundation

/// Local files. Nothing here ever leaves the machine.
///   ~/Library/Application Support/Trailtype/model.ttlm     word-pair model (from the model fetcher)
///   ~/Library/Application Support/Trailtype/dicts/         Hunspell en_US, de_DE_frami, nl_NL (.aff/.dic)
///   ~/Library/Application Support/Trailtype/llm.gguf       small local LLM (Qwen3, GGUF)
///   ~/Library/Application Support/Trailtype/learned-undos.tsv   typed<TAB>fixed per line
///   ~/Library/Application Support/Trailtype/deny-apps.txt  extra bundle ids to leave alone
///   ~/Library/Logs/Trailtype/trailtype.jsonl               outcomes only, never text
enum Store {
    static let support: URL = {
        let u = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Trailtype", isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true,
                                                 attributes: [.posixPermissions: 0o700])
        return u
    }()

    static var modelPath: String { support.appendingPathComponent("model.ttlm").path }
    static var dictsPath: String { support.appendingPathComponent("dicts").path }
    static var llmPath: String { support.appendingPathComponent("llm.gguf").path }
    private static var undoURL: URL { support.appendingPathComponent("learned-undos.tsv") }
    private static var denyURL: URL { support.appendingPathComponent("deny-apps.txt") }

    static func learnedUndos() -> [(String, String)] {
        guard let s = try? String(contentsOf: undoURL, encoding: .utf8) else { return [] }
        return s.split(separator: "\n").compactMap { line in
            let p = line.split(separator: "\t", maxSplits: 1).map(String.init)
            return p.count == 2 ? (p[0], p[1]) : nil
        }
    }

    static func appendUndo(typed: String, fixed: String) {
        let line = "\(typed)\t\(fixed)\n"
        if let h = try? FileHandle(forWritingTo: undoURL) {
            h.seekToEndOfFile(); h.write(line.data(using: .utf8)!); try? h.close()
        } else {
            try? line.data(using: .utf8)!.write(to: undoURL)
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: undoURL.path)
        }
    }

    static func extraDenied() -> Set<String> {
        guard let s = try? String(contentsOf: denyURL, encoding: .utf8) else { return [] }
        return Set(s.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty && !$0.hasPrefix("#") })
    }
}

/// Append-only JSONL log of outcomes. Contains no typed text.
enum EventLog {
    static let url: URL = {
        let dir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/Trailtype", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("trailtype.jsonl")
    }()

    private static let queue = DispatchQueue(label: "trailtype.log")

    static func write(_ fields: [String: Any]) {
        var f = fields
        f["ts"] = ISO8601DateFormatter().string(from: Date())
        queue.async {
            guard var data = try? JSONSerialization.data(withJSONObject: f, options: [.sortedKeys]) else { return }
            data.append(0x0A)
            if let h = try? FileHandle(forWritingTo: url) {
                h.seekToEndOfFile(); h.write(data); try? h.close()
            } else {
                try? data.write(to: url)
            }
        }
    }
}
