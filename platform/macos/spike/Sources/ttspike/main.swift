import AppKit
import ApplicationServices
import Carbon
import SpikeCore

// ttspike – measure which apply path works in which app.
//
//   ttspike run [ax|keys|auto] [--blind]
//                                watch typing; when you type "teh" and two more
//                                words, fix it 2 words behind the cursor.
//                                --blind lets the keys path edit where AX
//                                can't read the text (terminals); default off
//   ttspike selftest <ax|keys> <bundle-id> [--real-keys]
//                                type a test sentence into the focused field
//                                after 3 s, only if <bundle-id> is frontmost
//   ttspike probe                print what AX exposes for the focused field
//   ttspike report               capability matrix from the results log
//
// Needs Accessibility permission for the app running it (Terminal, iTerm…).
// Logs outcomes only, never typed text: ~/Library/Logs/Trailtype/spike.jsonl

final class Spike {
    let method: Method
    let allowBlind: Bool
    let tracker = Tracker()
    var onApplied: (() -> Void)?

    // Shared between the tap thread and the apply queue.
    private let lock = NSLock()
    private var applying = false
    private var scheduled = false
    private var held: [CGEvent] = []
    private var markedSeen = 0       // our own + replayed keyDowns seen by the tap
    private var cancelRequested = false
    private var deadKeyPending = false
    private var tapPort: CFMachPort?
    private let applyQueue = DispatchQueue(label: "trailtype.apply")

    init(method: Method, allowBlind: Bool) { self.method = method; self.allowBlind = allowBlind }

    var appID: String {
        // NSWorkspace is main-thread state; this is good enough for logging.
        NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "unknown"
    }

    /// The tap gets its own thread and run loop, so it keeps passing events
    /// (including the ones we post) while an edit is in progress.
    func start() {
        let ready = DispatchSemaphore(value: 0)
        let t = Thread { [unowned self] in
            let mask = (1 << CGEventType.keyDown.rawValue) | (1 << CGEventType.keyUp.rawValue)
                | (1 << CGEventType.leftMouseDown.rawValue)
                | (1 << CGEventType.rightMouseDown.rawValue)
            let me = Unmanaged.passUnretained(self).toOpaque()
            guard let port = CGEvent.tapCreate(
                tap: .cgSessionEventTap, place: .headInsertEventTap, options: .defaultTap,
                eventsOfInterest: CGEventMask(mask),
                callback: { _, type, event, info in
                    Unmanaged<Spike>.fromOpaque(info!).takeUnretainedValue().handle(type: type, event: event)
                }, userInfo: me)
            else {
                fputs("event tap failed: grant Accessibility to the app running ttspike\n", stderr)
                exit(2)
            }
            self.tapPort = port
            CFRunLoopAddSource(CFRunLoopGetCurrent(), CFMachPortCreateRunLoopSource(nil, port, 0), .commonModes)
            CGEvent.tapEnable(tap: port, enable: true)
            ready.signal()
            CFRunLoopRun()
        }
        t.name = "trailtype.tap"
        t.start()
        ready.wait()
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main
        ) { [weak self] note in
            self?.tracker.reset()
            if let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication {
                AX.wakeUpAppAX(pid: app.processIdentifier)
            }
        }
        if let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier { AX.wakeUpAppAX(pid: pid) }
    }

    // Tap thread.
    func handle(type: CGEventType, event: CGEvent) -> Unmanaged<CGEvent>? {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            if let p = tapPort { CGEvent.tapEnable(tap: p, enable: true) }
            return Unmanaged.passUnretained(event)
        }
        let marker = event.getIntegerValueField(.eventSourceUserData)
        if marker == kOwnEventMarker {
            if type == .keyDown { lock.withLock { markedSeen += 1 } }
            return Unmanaged.passUnretained(event)
        }
        if type == .keyUp {
            // Hold key-ups with their key-downs so replayed keys stay paired.
            let hold: Bool = lock.withLock {
                if applying && marker != kReplayMarker, let c = event.copy() { held.append(c); return true }
                return false
            }
            return hold ? nil : Unmanaged.passUnretained(event)
        }
        if type != .keyDown {
            // Clicks are never held (their mouse-up isn't ours to hold). The caret
            // may move, so forget the context and cancel an edit not yet started.
            lock.withLock { cancelRequested = true }
            tracker.reset()
            return Unmanaged.passUnretained(event)
        }
        let isReplay = marker == kReplayMarker
        if isReplay { lock.withLock { markedSeen += 1 } }
        let hold: Bool = lock.withLock {
            if applying && !isReplay, let c = event.copy() { held.append(c); return true }
            return false
        }
        if hold { return nil }  // the user typed during an edit: replayed afterwards
        observe(type: type, event: event)
        return Unmanaged.passUnretained(event)
    }

    private func observe(type: CGEventType, event: CGEvent) {
        let flags = event.flags
        if flags.contains(.maskCommand) || flags.contains(.maskControl) { tracker.reset(); return }
        let key = CGKeyCode(event.getIntegerValueField(.keyboardEventKeycode))
        switch key {
        case 51 where flags.contains(.maskAlternate): tracker.reset(); return  // delete word
        case 51: tracker.backspace(); return
        case 36, 76,                                   // Return / Enter: line sent or new line
             117,                                      // forward delete
             123, 124, 125, 126, 115, 119, 116, 121, 53, 48:  // arrows, home/end, pg, esc, tab
            tracker.reset(); return
        default: break
        }
        var len = 0
        var chars = [UniChar](repeating: 0, count: 8)
        event.keyboardGetUnicodeString(maxStringLength: 8, actualStringLength: &len, unicodeString: &chars)
        // US International: ' and " are dead keys. What the app finally inserts
        // can differ from what we see per key (off-by-one), so after a dead key
        // we drop the context instead of guessing. 39 = quote key.
        if deadKeyPending { deadKeyPending = false; tracker.reset(); return }
        if len == 0 || key == 39 { deadKeyPending = true; tracker.reset(); return }
        tracker.typed(String(utf16CodeUnits: chars, count: len))
        if tracker.atBoundary, tracker.locate() != nil {
            let go: Bool = lock.withLock { if scheduled { return false }; scheduled = true; return true }
            if go { applyQueue.async { self.apply() } }
        }
    }

    private func waitMarked(_ target: Int) {
        let deadline = Date().addingTimeInterval(1.0)
        while lock.withLock({ markedSeen < target }) && Date() < deadline { usleep(2_000) }
    }

    // Apply queue.
    private func apply() {
        let t0 = DispatchTime.now()
        lock.withLock { applying = true; cancelRequested = false }
        usleep(30_000)  // let the app finish keys it already received
        let app = appID
        let role = AX.focusedElement().flatMap { AX.string($0, kAXRoleAttribute) }
        var used = method
        var out: Outcome
        let cancelled = lock.withLock { cancelRequested }
        if cancelled {
            out = Outcome(outcome: "skipped", reason: "click before edit")
        } else if SecureInput.isOn {
            out = Outcome(outcome: "skipped", reason: "secure input active")
            if let p = tracker.locate() { tracker.attempted(p, applied: false) }
        } else if let p = tracker.locate() {   // position as of now, not when scheduled
            let keys: () -> Outcome = {
                let base = self.lock.withLock { self.markedSeen }
                return applyViaKeys(p, allowBlind: self.allowBlind) { n in self.waitMarked(base + n) }
            }
            switch method {
            case .ax: out = applyViaAX(p)
            case .keys: out = keys()
            case .auto:
                if axWriteIsUnsafe(app) { out = keys(); used = .keys; break }
                out = applyViaAX(p); used = .ax
                if out.outcome == "fail" { out = keys(); used = .keys }
            }
            tracker.attempted(p, applied: out.outcome == "ok" || out.outcome == "unverified")
        } else {
            out = Outcome(outcome: "skipped", reason: "trigger gone before edit")
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        let replayed = releaseHeld()
        let heldMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        ResultLog.write(.init(app: app, method: used.rawValue, outcome: out.outcome,
                              reason: out.reason + (replayed > 0 ? ", replayed \(replayed) held keys" : ""),
                              latencyMs: ms, heldMs: heldMs, caretKept: out.caretKept, role: role))
        lock.withLock { scheduled = false }
        // Keys typed during the edit may have completed another trigger.
        if tracker.atBoundary, tracker.locate() != nil {
            let go: Bool = lock.withLock { if scheduled { return false }; scheduled = true; return true }
            if go { applyQueue.async { self.apply() } }
        }
        if let cb = onApplied { DispatchQueue.main.async(execute: cb) }
    }

    /// Replay held keys in order; stop holding once nothing new arrived.
    private func releaseHeld() -> Int {
        var total = 0
        // Safety limit: never keep holding the keyboard if replay misbehaves.
        let giveUp = Date().addingTimeInterval(2.0)
        // The marker has to come from the event source: on an event that already
        // carries a marker (self-test typing), setting the field has no effect,
        // and the tap would hold its own replays forever.
        let src = CGEventSource(stateID: .privateState)
        src?.userData = kReplayMarker
        while true {
            let batch: [CGEvent] = lock.withLock {
                let b = held
                held.removeAll()
                if b.isEmpty || Date() > giveUp { applying = false }
                return b
            }
            if batch.isEmpty { return total }
            let base = lock.withLock { markedSeen }
            var downs = 0
            for e in batch {
                e.setSource(src)
                e.setIntegerValueField(.eventSourceUserData, value: kReplayMarker)
                if e.type == .keyDown { downs += 1 }
                e.post(tap: .cghidEventTap)
            }
            waitMarked(base + downs)
            total += batch.count
        }
    }
}

enum SecureInput {
    /// True while a password field (or anything else) has enabled Secure Event Input.
    static var isOn: Bool { IsSecureEventInputEnabled() }
}

// MARK: - commands

func probe() {
    Timer.scheduledTimer(withTimeInterval: 2, repeats: true) { _ in
        let app = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "?"
        guard let el = AX.focusedElement() else { print("\(app): no focused element"); return }
        let role = AX.string(el, kAXRoleAttribute) ?? "?"
        let sel = AX.range(el)
        let valueLen = (AX.string(el, kAXValueAttribute) as NSString?)?.length
        print("\(app) role=\(role) caret=\(sel.map { "\($0.location)+\($0.length)" } ?? "-")",
              "valueLen=\(valueLen.map(String.init) ?? "-")",
              "rangeSettable=\(AX.settable(el, kAXSelectedTextRangeAttribute))",
              "textSettable=\(AX.settable(el, kAXSelectedTextAttribute))",
              "secureInput=\(SecureInput.isOn)")
    }
    RunLoop.main.run()
}

func report() {
    let rows = ResultLog.readAll()
    var m: [String: [String: [String: Int]]] = [:]  // app -> method -> outcome -> n
    for r in rows { m[r.app, default: [:]][r.method, default: [:]][r.outcome, default: 0] += 1 }
    print("app".padding(toLength: 40, withPad: " ", startingAt: 0), "method  ok/total  other outcomes")
    for app in m.keys.sorted() {
        for (method, oc) in m[app]!.sorted(by: { $0.key < $1.key }) {
            let total = oc.values.reduce(0, +)
            let other = oc.filter { $0.key != "ok" }.map { "\($0.key)=\($0.value)" }.sorted().joined(separator: " ")
            print(app.padding(toLength: 40, withPad: " ", startingAt: 0),
                  method.padding(toLength: 6, withPad: " ", startingAt: 0),
                  "\(oc["ok", default: 0])/\(total)".padding(toLength: 9, withPad: " ", startingAt: 0), other)
        }
    }
    print("\nlog: \(ResultLog.url.path)")
}

func selftest(_ method: Method, expect: String?, realKeys: Bool) {
    // Blind keys edits are allowed here: the text is our own test sentence.
    let spike = Spike(method: method, allowBlind: true)
    spike.start()
    print("Focus an empty text field in the app to test. Typing starts in 3 s…")
    DispatchQueue.main.asyncAfter(deadline: .now() + 3) {
        // Never type into whatever happens to be in front.
        guard let expect, spike.appID == expect else {
            print("abort: frontmost app is \(spike.appID), expected \(expect ?? "(none given)"). Nothing typed.")
            exit(3)
        }
        spike.onApplied = {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { exit(0) }
        }
        // Typed as if by the user: the tap sees and tracks it.
        if realKeys {
            // Real key presses through your layout; the apostrophe is a dead
            // key on US International and must not shift the edit position.
            typeKeys("it's teh cat sat on the mat ", marker: kSelfTestMarker)
        } else {
            typeUnicode("trailtype spike teh cat sat on the mat ", marker: kSelfTestMarker)
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) {
            ResultLog.write(.init(app: spike.appID, method: method.rawValue, outcome: "fail",
                                  reason: "trigger never fired (keys not seen by tap)", latencyMs: 0))
            exit(1)
        }
    }
    RunLoop.main.run()
}

let args = CommandLine.arguments.dropFirst()
let cmd = args.first ?? "help"
let method = Method(rawValue: args.dropFirst().first ?? "auto") ?? .auto

guard cmd == "report" || cmd == "help" || AX.trusted(prompt: true) else {
    print("Accessibility permission missing: System Settings › Privacy & Security › Accessibility,",
          "enable the app you run ttspike from, then run again.")
    exit(2)
}

switch cmd {
case "run":
    let blind = args.contains("--blind")
    let s = Spike(method: method, allowBlind: blind)
    s.start()
    print("ttspike: method=\(method.rawValue) blind=\(blind). Type \"teh\" followed by two more words anywhere. Ctrl-C to stop.")
    RunLoop.main.run()
case "selftest":
    // ttspike selftest <ax|keys> <expected-bundle-id>
    selftest(method == .auto ? .ax : method, expect: args.dropFirst(2).first(where: { !$0.hasPrefix("--") }),
             realKeys: args.contains("--real-keys"))
case "probe": probe()
case "report": report()
default:
    print("usage: ttspike run [ax|keys|auto] [--blind] | selftest <ax|keys> <bundle-id> [--real-keys] | probe | report")
}
