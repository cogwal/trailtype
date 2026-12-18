// Full local pipeline with a real helper and an in-memory field.
// Neither the event tap nor the real Keys/AX/Store implementations are linked
// into the input path. No CGEvent is posted. Only the fixtures below are used.
import AppKit

enum Field {
    private static let lock = NSLock()
    private static var text = ""
    private static var edits = 0
    static let newline = DispatchSemaphore(value: 0)

    static func accept(_ event: CGEvent) {
        guard event.type == .keyDown else { return }
        if event.getIntegerValueField(.keyboardEventKeycode) == 36 {
            newline.signal()
            return
        }
        var n = 0, buf = [UniChar](repeating: 0, count: 8)
        event.keyboardGetUnicodeString(maxStringLength: 8, actualStringLength: &n, unicodeString: &buf)
        lock.withLock { text += String(utf16CodeUnits: buf, count: n) }
    }

    static func matches(_ expected: String, _ after: Int) -> Bool {
        lock.withLock {
            let start = text.utf16.count - after - expected.utf16.count
            return start >= 0 && (text as NSString).substring(
                with: NSRange(location: start, length: expected.utf16.count)) == expected
        }
    }

    static func replace(_ length: Int, _ after: Int, _ fixed: String) {
        lock.withLock {
            let range = NSRange(location: text.utf16.count - after - length, length: length)
            text = (text as NSString).replacingCharacters(in: range, with: fixed)
            edits += 1
        }
    }

    static func take() -> (String, Int) {
        lock.withLock {
            defer { text = ""; edits = 0 }
            return (text, edits)
        }
    }
}

let base = NSHomeDirectory() + "/Library/Application Support/Trailtype"
let brain = BrainClient(exe: FileManager.default.currentDirectoryPath + "/dist/trailtype-brain",
                        args: ["--span", "--model", base + "/model.ttlm", "--layout", "us-intl",
                               "--llm", base + "/llm.gguf", "--dicts", base + "/dicts"]
                            // TT_PIPE_LINE_FIX=1: the helper as `trailtype --line-fix` starts it.
                            + (ProcessInfo.processInfo.environment["TT_PIPE_LINE_FIX"] == "1"
                               ? ["--staged", "--return-ms", "95", "--line-fix"] : []))
let warm = DispatchSemaphore(value: 0)
brain.onDone = { if $0 == 0 { warm.signal() } }
precondition(brain.start())
brain.send("F\t0")
precondition(warm.wait(timeout: .now() + .seconds(30)) == .success)
let engine = Engine(brain: brain, options: Engine.Options())
Keys.engine = engine

func key(_ code: CGKeyCode, text: String = "") {
    let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: true)!
    event.flags = []
    let chars = Array(text.utf16)
    event.keyboardSetUnicodeString(stringLength: chars.count, unicodeString: chars)
    if engine.handle(type: .keyDown, event: event) != nil { Field.accept(event) }
}

func finishLine() -> (String, Int) {
    let start = Stages.now()
    key(36)
    precondition(Field.newline.wait(timeout: .now() + .seconds(3)) == .success)
    let result = Field.take()
    print("Return \(Double(Stages.now() - start) / 1e6) ms, edits \(result.1), text \(result.0.debugDescription)")
    return result
}

_ = finishLine()  // blank Return establishes a known word boundary
let cases = [
    ("I still need tot ype quite nicely", "I still need to type quite nicely"),
    ("hello world how ar you today", "hello world how are you today"),
    ("let's gof or a walk together", "let's go for a walk together"),
    ("I use wrld.txt and foo_bar in tests", "I use wrld.txt and foo_bar in tests")
]
for (typed, gold) in cases {
    for ch in typed {
        key(0, text: String(ch))
        usleep(65_000)
    }
    let (observed, edits) = finishLine()
    precondition(observed == gold && edits == (typed == gold ? 0 : 1), "unexpected repair: \(observed)")
}
// A burst faster than inference can complete. A timeout is fine. Late edits
// must never migrate to the next generation, or lose an in-flight character.
for _ in 0..<4 {
    for ch in cases[0].0 { key(0, text: String(ch)) }
    let (observed, _) = finishLine()
    precondition(observed == cases[0].0 || observed == cases[0].1)
    let clean = "I still need to type quite nicely"
    for ch in clean { key(0, text: String(ch)) }
    let (next, count) = finishLine()
    precondition(next == clean && count == 0)
}
brain.shutdown()
print("PASS: real Swift client, sandboxed Rust helper, in-memory edits and Return replay")
