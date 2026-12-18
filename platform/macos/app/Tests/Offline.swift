// These in-memory doubles replace the helper, application I/O, storage and
// system event output at compile time. Never start the live event tap.
import AppKit

let kOwnEventMarker: Int64 = 1
let kReplayMarker: Int64 = 2

enum SecureInput { static var isOn = false }

enum Store {
    static func extraDenied() -> Set<String> { [] }
    static func appendUndo(typed: String, fixed: String) {}
}

enum EventLog {
    static let replayed = DispatchSemaphore(value: 0)
    static let undone = DispatchSemaphore(value: 0)
    static func write(_ fields: [String: Any]) {
        switch fields["event"] as? String {
        case "replayed": replayed.signal()
        case "undo": undone.signal()
        default: break
        }
    }
}

#if !PIPE_TEST
final class BrainClient {
    struct Fix { let typed: String, fixed: String, posterior: Double }
    var onFix: ((UInt64, Int, Fix) -> Void)?
    var onSpan: ((UInt64, Int, Int, Fix) -> Void)?
    var onDone: ((UInt64) -> Void)?
    var onRestart: (() -> Void)?
    var lines: [String] = []
    var learned: [String] = []
    func send(_ line: String) { lines.append(line) }
    func learnUndo(typed: String, fixed: String) { learned.append(typed + ">" + fixed) }
}

#endif

enum AX {
    private static let lock = NSLock()
    private static var app = "offline"
    static var frontApp: String {
        get { lock.withLock { app } }
        set { lock.withLock { app = newValue } }
    }
    static func focusedElement() -> AXUIElement? { nil }
    static func caret(_ el: AXUIElement) -> CFRange? { nil }
    static func text(_ el: AXUIElement, in range: CFRange) -> String? { nil }
    static func wakeUp(pid: pid_t) { fatalError() }
    static var confirmSuffix: ((String) -> Bool?)?
    static var failReadBack = false
    static func confirm(expected: String, charsAfter: Int) -> Bool? {
        #if PIPE_TEST
        return Field.matches(expected, charsAfter)
        #else
        if failReadBack && expected == "world" { return false }
        if let check = confirmSuffix, charsAfter == 0 { return check(expected) }
        return true
        #endif
    }
    static func replaceDirect(expected: String, fixed: String, charsAfter: Int,
                              requireApp: String?, valid: @escaping () -> Bool) -> DirectEdit.Result {
        fatalError("unexpected AX request")
    }
}

enum Keys {
    static weak var engine: Engine?
    static var events: [String] = []
    static func replay(_ event: CGEvent) {
        let action = event.type == .keyDown ? "replay" : "release"
        events.append("\(action) \(event.getIntegerValueField(.keyboardEventKeycode))")
        event.setIntegerValueField(.eventSourceUserData, value: kReplayMarker)
        _ = engine!.handle(type: event.type, event: event)
        #if PIPE_TEST
        Field.accept(event)
        #endif
    }

    static func replace(oldLen: Int, charsAfter: Int, with replacement: String) -> Int {
        #if PIPE_TEST
        Field.replace(oldLen, charsAfter, replacement)
        #endif
        events.append("replace \(oldLen) \(charsAfter) \(replacement)")
        return 0
    }
}

#if !PIPE_TEST
final class Session {
    let brain = BrainClient()
    let engine: Engine

    init(app: String = "offline") {
        AX.frontApp = app
        Keys.events = []
        engine = Engine(brain: brain, options: Engine.Options())
        Keys.engine = engine
        precondition(!press(36)) // blank line passes through and starts generation 1
    }

    // Construct an in-memory CGEvent. Nothing is posted to macOS.
    @discardableResult
    func press(_ key: CGKeyCode, text: String = "", flags: CGEventFlags = []) -> Bool {
        let event = CGEvent(keyboardEventSource: nil, virtualKey: key, keyDown: true)!
        event.flags = flags
        let chars = Array(text.utf16)
        event.keyboardSetUnicodeString(stringLength: chars.count, unicodeString: chars)
        return engine.handle(type: key == 61 ? .flagsChanged : .keyDown, event: event) == nil
    }

    func release(_ key: CGKeyCode) {
        let event = CGEvent(keyboardEventSource: nil, virtualKey: key, keyDown: false)!
        _ = engine.handle(type: .keyUp, event: event)
    }

    func click() {
        let event = CGEvent(source: nil)!
        _ = engine.handle(type: .leftMouseDown, event: event)
    }

    func type(_ text: String) {
        for c in text { precondition(!press(0, text: String(c))) }
    }

    func fix() {
        brain.onSpan?(1, 1, 1, .init(typed: "wrld", fixed: "world", posterior: 1))
    }

    func awaitReplay() {
        precondition(EventLog.replayed.wait(timeout: .now() + .seconds(2)) == .success)
    }
}
#endif
