import AppKit
import ApplicationServices

/// Watches typing, feeds finished tokens to the core, and applies its fixes
/// behind the cursor with verified AX writes or synthetic keys.
final class Engine {
    struct Options {
        var directTextEdit = false  // opt in to AX writes for TextEdit only
        var shadow = false          // decide but never edit (log only)
        var layout = "us-intl"
        var maxHoldMs = 400.0       // never hold the user's keys longer than this
        var pauseMs = 300.0         // slow apps: fix only after this long without a key
    }

    /// Apps that draw every synthetic key (the cursor visibly jumps): there a
    /// fix waits for a pause in typing, unless a Return is waiting for it.
    static let waitForPause = ["net.whatsapp.", "ru.keepcoder.Telegram", "org.telegram."]

    /// Bundle-id prefixes where Trailtype never edits: terminals (edits would
    /// be blind and go through a line editor), code editors, password managers.
    static let defaultDeny = [
        "com.mitchellh.ghostty", "com.apple.Terminal", "com.googlecode.iterm2", "net.kovidgoyal.kitty",
        "io.alacritty", "dev.warp.", "com.github.wez.wezterm",
        "com.microsoft.VSCode", "com.todesktop.230313mzl4w4u92", "com.jetbrains.", "com.apple.dt.Xcode",
        "com.sublimetext.", "dev.zed.Zed",
        "com.1password.", "com.agilebits.", "com.bitwarden.", "com.apple.keychainaccess",
    ]

    private let opts: Options
    private let brain: BrainClient
    private var gen: UInt64 = 0          // context generation; the helper drops stale tokens
    private var returnGate: ReturnGate?
    private let buffer = TextBuffer()
    private let deny: [String]

    private let lock = NSLock()
    private var applying = false
    // Focus changes invalidate a held Return, which could submit a different
    // field. A helper restart or replay of an earlier Return is not a focus change.
    private var focusEpoch: UInt64 = 0
    private var held: [(event: CGEvent, focus: UInt64, returnApp: String?)] = []
    private var markedSeen = 0
    private var cancelRequested = false
    /// Fixes to apply, by token id: one token (word mode) or a span of tokens (span mode).
    private var pending: [(first: Int, last: Int, fix: BrainClient.Fix)] = []
    private var scheduled = false
    private var lastFix: (first: Int, last: Int, typed: String, fixed: String)?  // token ids
    private var lastRightOption: TimeInterval = 0
    private var rightOptionDown = false
    private var lastPushAt: UInt64 = 0     // when the last finished word went to the helper
    private var appliedCount = 0
    private var lastKeyAt: UInt64 = 0     // last key the user typed (for the pause in slow apps)
    private var pendingDead: Character?   // US International dead key waiting for its letter
    private var tapPort: CFMachPort?
    private let applyQueue = DispatchQueue(label: "trailtype.apply")

    init(brain: BrainClient, options: Options) {
        self.brain = brain
        self.opts = options
        self.deny = Engine.defaultDeny + Array(Store.extraDenied())

        brain.onFix = { [weak self] g, id, fix in self?.received(gen: g, first: id, last: id, fix: fix) }
        brain.onSpan = { [weak self] g, a, b, fix in self?.received(gen: g, first: a, last: b, fix: fix) }
        brain.onDone = { [weak self] g in
            guard let self else { return }
            self.lock.withLock { self.returnGate?.finish(g) }
        }
        brain.onRestart = { [weak self] in self?.resetContext(why: "helper restarted") }
    }

    private var frontApp: String { AX.frontApp }

    private func denied(_ app: String) -> Bool {
        app.isEmpty || app == "unknown" || deny.contains { app.hasPrefix($0) }
    }

    // MARK: - lifecycle

    func start() {
        let ready = DispatchSemaphore(value: 0)
        let t = Thread { [unowned self] in
            var mask: CGEventMask = 0
            for type in [CGEventType.keyDown, .keyUp, .flagsChanged, .leftMouseDown, .rightMouseDown, .otherMouseDown] {
                mask |= CGEventMask(1) << CGEventMask(type.rawValue)
            }
            let me = Unmanaged.passUnretained(self).toOpaque()
            guard let port = CGEvent.tapCreate(
                tap: .cgSessionEventTap, place: .headInsertEventTap, options: .defaultTap,
                eventsOfInterest: mask,
                callback: { _, type, event, info in
                    Unmanaged<Engine>.fromOpaque(info!).takeUnretainedValue().handle(type: type, event: event)
                }, userInfo: me)
            else {
                fputs("trailtype: event tap failed; grant Accessibility to this app\n", stderr)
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
            self?.resetContext(focusChanged: true, why: "app switched")
            if let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication {
                AX.wakeUp(pid: app.processIdentifier)
            }
        }
        if let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier { AX.wakeUp(pid: pid) }
        EventLog.write(["event": "start", "shadow": opts.shadow])
    }

    /// `why` is counted (a number per reason, no text) so a test shows what
    /// throws the context away.
    private func resetContext(atWordStart: Bool = false, focusChanged: Bool = false, why: String) {
        Stages.count("reset: \(why)")
        lock.withLock {
            if focusChanged {
                focusEpoch += 1
                cancelRequested = true
            }
            returnGate?.cancel()
            buffer.reset(atWordStart: atWordStart)
            gen += 1
            brain.send("R\t\(gen)")
            pending.removeAll()
            lastFix = nil
            pendingDead = nil
        }
    }

    // MARK: - tap thread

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
        let isReplay = marker == kReplayMarker
        switch type {
        case .flagsChanged:
            detectUndoHotkey(event)
            return Unmanaged.passUnretained(event)
        case .keyDown, .keyUp:
            if isReplay {
                if type == .keyDown { lock.withLock { markedSeen += 1 } }
            } else {
                let returnStart = type == .keyDown && isReturn(event) ? DispatchTime.now() : nil
                let returnApp = returnStart == nil ? nil : frontApp
                let hold: Bool = lock.withLock {
                    guard applying, let copy = event.copy() else { return false }
                    held.append((copy, focusEpoch, returnApp))
                    return true
                }
                if hold { return nil }
                if let app = returnApp, let start = returnStart {
                    let holding = endLine(event, app: app, start: start)
                    Stages.record("tap: Return handled", since: start.uptimeNanoseconds)
                    if holding { return nil }
                }
            }
            if type == .keyDown {
                let t = Stages.now()
                observe(event)
                if !isReplay { Stages.record("tap: key handled (capture+buffer+send)", since: t) }
            }
            return Unmanaged.passUnretained(event)
        default:
            // Clicks pass through; the caret may move, so drop the context.
            resetContext(focusChanged: true, why: "mouse click")
            return Unmanaged.passUnretained(event)
        }
    }

    /// Double-tap of Right Option (no other key in between) = undo last fix.
    private func detectUndoHotkey(_ event: CGEvent) {
        let key = event.getIntegerValueField(.keyboardEventKeycode)
        guard key == 61 else { lastRightOption = 0; return }  // 61 = right option
        let down = event.flags.contains(.maskAlternate)
        if down && !rightOptionDown {
            let now = ProcessInfo.processInfo.systemUptime
            if now - lastRightOption < 0.35 {
                lastRightOption = 0
                applyQueue.async { self.undo() }
            } else {
                lastRightOption = now
            }
        }
        rightOptionDown = down
    }

    private func isReturn(_ event: CGEvent) -> Bool {
        let key = event.getIntegerValueField(.keyboardEventKeycode)
        let f = event.flags
        return (key == 36 || key == 76) && !f.contains(.maskCommand) && !f.contains(.maskControl)
            && !f.contains(.maskAlternate)
    }

    /// Return: the last word of the line is finished. Decide it (and any word
    /// still waiting for right context) before the Return reaches the app,
    /// because in chat apps Return sends the message. Returns true if the
    /// Return is held until the fixes are applied.
    private func endLine(_ event: CGEvent, app: String, start: DispatchTime) -> Bool {
        guard !denied(app), !SecureInput.isOn else { return false }
        let holding = lock.withLock {
            // A normal batch may have started since the tap's hold check.
            if applying, let copy = event.copy() { held.append((copy, focusEpoch, app)); return true }
            guard pendingDead == nil else { return false }
            let finished = buffer.endLine()
            guard !buffer.tokens.isEmpty else { return false }
            pushLocked(finished)
            brain.send("F\t\(gen)")
            guard !opts.shadow, let copy = event.copy() else { return false }
            returnGate = ReturnGate(generation: gen, app: app, start: start)
            applying = true
            cancelRequested = false
            held.append((copy, focusEpoch, app))
            return true
        }
        // Reuse a scheduled batch (including one waiting for a typing pause).
        // Two separate jobs could each release the other's held keys.
        if holding { schedule() }
        return holding
    }

    /// Send finished tokens to the helper. Call with `lock` held.
    private func pushLocked(_ finished: [TextBuffer.Token]) {
        for tok in finished {
            brain.send("P\t\(gen)\t\(tok.id)\t\(tok.text)")
        }
        if !finished.isEmpty { lastPushAt = Stages.now() }
    }

    /// A fix from the helper (reader thread).
    private func received(gen g: UInt64, first: Int, last: Int, fix: BrainClient.Fix) {
        let ready: Bool = lock.withLock {
            if lastPushAt > 0 { Stages.record("pipe: last word sent -> fix received", since: lastPushAt) }
            guard g == gen, let fi = buffer.index(of: first),
                  let li = buffer.index(of: last), fi <= li else { return false }
            if let gate = returnGate, gate.generation == g, !gate.acceptsFixes { return false }
            pending.append((first, last, fix))
            // The target needs a boundary. A later word may already be
            // underway by the time the helper replies, or stop mid-word.
            // There is no need to wait for yet another space in that case.
            return pendingDead == nil && (buffer.endsWithWhitespace || buffer.lineEnded ||
                buffer.isStandalone(first: fi, last: li))
        }
        if ready { schedule() }
    }

    private func observe(_ event: CGEvent) {
        lastRightOption = 0  // any key breaks a double-tap
        lock.withLock { lastKeyAt = Stages.now() }
        // Never read along where we never edit: the helper must not see (or,
        // with --trace, log) what is typed in terminals and password managers.
        let app = frontApp
        if denied(app) { resetContext(why: "denied app"); return }
        // Check before interpreting shortcuts, backspace or a dead key too.
        if SecureInput.isOn { resetContext(why: "secure input"); return }
        let flags = event.flags
        if flags.contains(.maskCommand) || flags.contains(.maskControl) { resetContext(why: "cmd/ctrl shortcut"); return }
        let key = CGKeyCode(event.getIntegerValueField(.keyboardEventKeycode))
        let dead = opts.layout == "us-intl"
            ? DeadKeys.accent(key: key, shift: flags.contains(.maskShift), option: flags.contains(.maskAlternate))
            : nil
        let accent: Character? = lock.withLock { let a = pendingDead; pendingDead = nil; return a }
        if accent != nil && (dead != nil || [51, 36, 76, 117, 123, 124, 125, 126, 115, 119, 116, 121, 53, 48].contains(key)) {
            resetContext(why: "dead key + edit key"); return  // dead key followed by an edit key or another dead key: not sure what the app shows
        }
        switch key {
        case 51 where flags.contains(.maskAlternate):
            resetContext(why: "option-backspace"); return
        case 51:
            let ok: Bool = lock.withLock {
                switch buffer.backspace() {
                case .reset: return false
                case let .kept(withdrawn, reopen):
                    // the first withdrawn token in the text goes, with everything after it
                    // (popped from the end, so it is the last one; ids aren't in text order after a fix)
                    if let id = withdrawn.last { brain.send("K\t\(gen)\t\(id)") }
                    if reopen { brain.send("O\t\(gen)") }
                    if !withdrawn.isEmpty { Stages.count("backspace: word reopened") }
                    return true
                }
            }
            if !ok { resetContext(why: "backspace past known text") }
            return
        case 36, 76:
            resetContext(atWordStart: true, why: "return"); return
        case 123, 124, 125, 126:
            resetContext(why: "arrow key"); return
        case 117, 115, 119, 116, 121, 53, 48:
            resetContext(why: "delete/home/end/page/esc/tab"); return
        default: break
        }
        var len = 0
        var chars = [UniChar](repeating: 0, count: 8)
        event.keyboardGetUnicodeString(maxStringLength: 8, actualStringLength: &len, unicodeString: &chars)
        if accent == nil, dead != nil {
            lock.withLock { pendingDead = dead }  // wait for the letter it combines with
            return
        }
        if len == 0 { resetContext(why: "key without text"); return }
        var typed = String(utf16CodeUnits: chars, count: len)
        // Function keys etc. report control or private-use codes and insert nothing.
        if typed.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F || (0xF700...0xF8FF).contains($0.value) }) {
            resetContext(why: "function key"); return
        }
        var composed = false
        if let a = accent {
            guard let out = DeadKeys.compose(a, typed) else { resetContext(why: "dead key not composable"); return }
            typed = out.text
            composed = out.composed
        }
        if let generation = lock.withLock({ buffer.needsSeed ? gen : nil }) {
            guard seedFromScreen(app: app, generation: generation) else { return }
        }
        let ready: Bool = lock.withLock {
            let r = buffer.type(typed, composed: composed)
            pushLocked(r.tokens)
            if r.space { brain.send("B\t\(gen)") }
            return !pending.isEmpty && typed.last?.isWhitespace == true
        }
        if ready { schedule() }
    }

    /// After a click, arrow key or app switch: read the text before the caret
    /// once (before this key reaches the app) so the first words have their
    /// left context. Only in apps that expose their text; it is never edited.
    private func seedFromScreen(app: String, generation: UInt64) -> Bool {
        let t = Stages.now()
        var before: String?
        var fromStart = false
        if let el = AX.focusedElement(), let c = AX.caret(el), c.length == 0 {
            if c.location == 0 {
                before = ""  // an empty field, or the caret at its start: a known word start
                fromStart = true
            } else {
                let loc = max(0, c.location - 400)
                before = AX.text(el, in: CFRange(location: loc, length: c.location - loc))
                fromStart = loc == 0
            }
        }
        Stages.record("seed: AX read before caret", since: t)
        // An activation notification can reset the generation during a
        // slow AX read. Never attach that reply to the next field.
        guard frontApp == app, !SecureInput.isOn else {
            resetContext(focusChanged: true, why: "focus changed during seed")
            return false
        }
        return lock.withLock {
            guard gen == generation, buffer.needsSeed else { return false }
            guard let b = before, !b.isEmpty || fromStart else {
                buffer.seedSkipped()
                Stages.count("seed: no text from app")
                return true
            }
            let ctx = buffer.seed(b, fromStart: fromStart)
            sendSeedLocked(ctx)
            Stages.count("seed: context read")
            return true
        }
    }

    private func sendSeedLocked(_ ctx: String) {
        // the protocol is tab- and line-separated
        let flat = ctx.map { $0 == "\t" || $0.isNewline ? " " : String($0) }.joined()
        if !flat.isEmpty { brain.send("C\t\(gen)\t\(flat)") }
    }

    /// The helper already spliced its proposed fix into its context.
    /// After undo, invalidate queued proposals made from that spelling
    /// and supply the restored prefix as read-only history.
    private func refreshAfterUndo() {
        lock.withLock {
            guard !cancelRequested else { return }
            gen += 1
            pending.removeAll()
            brain.send("R\t\(gen)")
            let prefix = buffer.finishedContext.suffix(401)
            let complete = prefix.count > 400 ? prefix.drop(while: { !$0.isWhitespace }) : prefix
            sendSeedLocked(String(complete))
        }
    }

    private func schedule() {
        let go: Bool = lock.withLock { if scheduled { return false }; scheduled = true; return true }
        if go { applyQueue.async { self.applyPending() } }
    }

    // MARK: - apply queue

    private func waitMarked(_ target: Int, until limit: DispatchTime = .distantFuture) {
        let deadline = min(DispatchTime.now() + .seconds(1), limit)
        while lock.withLock({ markedSeen < target }) && DispatchTime.now() < deadline { usleep(2_000) }
    }

    private func endHold() -> Int {
        var total = 0
        // Safety limit: never keep holding the keyboard if replay misbehaves.
        let giveUp = DispatchTime.now() + .seconds(2)
        while true {
            let (batch, released) = lock.withLock {
                let b = held
                held.removeAll()
                let release = b.isEmpty || DispatchTime.now() > giveUp
                if release {
                    applying = false
                    returnGate = nil
                }
                return (b, release)
            }
            if batch.isEmpty { return total }
            let base = lock.withLock { markedSeen }
            var downs = 0
            for key in batch {
                // Drop only stale Return downs. Always release held key-ups
                // (including auto-repeat) and preserve all other events in order.
                if let app = key.returnApp {
                    let changed = lock.withLock { focusEpoch != key.focus }
                    if changed || frontApp != app {
                        // Activation notifications may still be queued on the
                        // main thread. Invalidate the old generation now.
                        if !changed { resetContext(focusChanged: true, why: "app switched during hold") }
                        Stages.count("return: cancelled after focus change")
                        continue
                    }
                }
                if key.event.type == .keyDown { downs += 1 }
                Keys.replay(key.event)
                total += 1
            }
            if released { return total } // never drain a new job's events
            waitMarked(base + downs)
        }
    }

    private func applyPending() {
        let app = frontApp
        if Engine.waitForPause.contains(where: { app.hasPrefix($0) }) && !opts.shadow {
            // Wait for a pause (at most 3 s), but yield to Return.
            let tw = Stages.now()
            let giveUp = DispatchTime.now() + .seconds(3)
            while DispatchTime.now() < giveUp {
                let idle = lock.withLock { applying || pending.isEmpty ||
                    Double(Stages.now() &- lastKeyAt) / 1e6 >= opts.pauseMs }
                if idle { break }
                usleep(10_000)
            }
            Stages.record("apply: waited for typing pause (slow app)", since: tw)
        }

        // Claim the batch under the tap's lock. If Return has already been
        // held, its deadline includes time spent in the queue and settling.
        let job: (ReturnGate?, Bool)? = lock.withLock {
            guard applying || (!pending.isEmpty && pendingDead == nil) else {
                // A reset may have cleared the queue during the pause. Give
                // up ownership atomically, so a new Return can't get stranded.
                scheduled = false
                return nil
            }
            if !applying && !opts.shadow {
                applying = true
                cancelRequested = false
            }
            return (returnGate, applying)
        }
        guard let (gate, hold) = job else { return }
        let t0 = gate?.start ?? DispatchTime.now()
        let status = gate?.wait() ?? .ready
        let items = lock.withLock {
            let p = pending
            pending.removeAll()
            scheduled = false
            return p
        }
        if status == .timedOut {
            EventLog.write(["event": "return-timeout", "ms": ReturnGate.helperMs])
        }
        if status == .ready && !items.isEmpty && (gate?.app ?? app) == app {
            // Don't pay a 30 ms settling delay for empty flushes, or pay it
            // twice if waiting for the helper already gave the app that time.
            // The helper may already have spent longer than 30 ms
            // computing the fix after the last key reached the app.
            let lastInput = gate?.start ?? lock.withLock { DispatchTime(uptimeNanoseconds: lastKeyAt) }
            let settle = lastInput + .milliseconds(30)
            let now = DispatchTime.now()
            if hold && now < settle {
                Thread.sleep(forTimeInterval: Double(settle.uptimeNanoseconds - now.uptimeNanoseconds) / 1e9)
            }
            for item in items {
                if let gate, !gate.canStartEdit() { Stages.count("return: skipped late edit"); break }
                let outcome = applyOne(item.first, item.last, item.fix, app: app, gate: gate)
                let ms = Double(Stages.now() - t0.uptimeNanoseconds) / 1e6
                EventLog.write(["event": opts.shadow ? "would-fix" : "fix", "app": app, "outcome": outcome,
                                "posterior": (item.fix.posterior * 1e4).rounded() / 1e4, "ms": ms])
                if ms > opts.maxHoldMs { break }
            }
        }
        guard hold else { return }
        let replayed = endHold()
        Stages.record("apply: whole batch incl. hold/replay", since: t0.uptimeNanoseconds)
        if let gate { Stages.record("return: held until replayed", since: gate.start.uptimeNanoseconds) }
        if replayed > 0 { EventLog.write(["event": "replayed", "keys": replayed]) }
    }

    /// Apply one fix to the tokens with ids `first`...`last` (the same id
    /// for a one-word fix). Returns an outcome label (no text).
    private func applyOne(_ first: Int, _ last: Int, _ fix: BrainClient.Fix, app: String,
                          gate: ReturnGate?, undoing: Bool = false) -> String {
        if denied(app) { return "denied-app" }
        if opts.shadow { return "shadow" }
        if SecureInput.isOn { return "secure-input" }
        if lock.withLock({ cancelRequested }) { return "cancelled-click" }
        // Locate the tokens now; the user may have typed more since.
        enum Where { case at(charsAfter: Int, length: Int, keySafe: Bool, earlyText: String?), skip(String) }
        let located: Where = lock.withLock {
            guard let fi = buffer.index(of: first), let li = buffer.index(of: last), fi <= li else { return .skip("token-moved") }
            guard buffer.span(first: fi, last: li) == fix.typed else { return .skip("token-moved") }
            guard buffer.isStandalone(first: fi, last: li) else { return .skip("not-standalone") }
            let after = (buffer.text as NSString).substring(from: buffer.tokens[fi].start)
            // Arrow keys move by grapheme: only edit when graphemes == UTF-16 units.
            return .at(charsAfter: buffer.charsAfter(index: li),
                       length: buffer.tokens[li].end - buffer.tokens[fi].start,
                       keySafe: after.count == after.utf16.count && fix.fixed.count == fix.fixed.utf16.count &&
                            fix.typed.utf16.count == buffer.tokens[li].end - buffer.tokens[fi].start,
                       earlyText: buffer.endsWithWhitespace || buffer.lineEnded ? nil : after)
        }
        guard case let .at(charsAfter, length, keySafe, earlyText) = located else {
            if case let .skip(why) = located { return why }
            return "token-moved"
        }
        func stillCurrent() -> Bool {
            frontApp == app && !SecureInput.isOn && lock.withLock {
                !cancelRequested && pendingDead == nil && buffer.index(of: first) != nil && buffer.index(of: last) != nil
            }
        }

        func reflectEdit() {
            lock.withLock {
                guard let fi = buffer.index(of: first), let li = buffer.index(of: last) else { return }
                let ids = buffer.replaceSpan(first: fi, last: li, with: fix.fixed)
                if undoing {
                    lastFix = nil
                } else if let a = ids.first, let b = ids.last {
                    lastFix = (a, b, fix.typed, fix.fixed)
                }
            }
        }

        // An early reply can arrive in the middle of typing a later
        // word. Verify the entire suffix through the caret before moving
        // it. If AX is unavailable, wait for the usual space or Return.
        if let earlyText {
            guard stillCurrent() else { return "context-changed" }
            switch AX.confirm(expected: earlyText, charsAfter: 0) {
            case false?: return "ax-mismatch"
            case nil:
                if undoing { return "ax-unavailable" }
                lock.withLock {
                    if buffer.index(of: first) != nil && buffer.index(of: last) != nil {
                        pending.append((first, last, fix))
                    }
                }
                return "waiting-for-space"
            case true?: break
            }
        }
        let direct = opts.directTextEdit && app == "com.apple.TextEdit"
        if direct {
            let start = Stages.now()
            let result = AX.replaceDirect(expected: fix.typed, fixed: fix.fixed, charsAfter: charsAfter,
                                          requireApp: app, valid: stillCurrent)
            Stages.record("apply: direct AX replace", since: start)
            switch result {
            case .applied:
                reflectEdit()
                return "ok-direct"
            case .uncertain:
                resetContext(why: "direct edit unconfirmed")
                return "ax-uncertain"
            case .mismatch: return "ax-mismatch"
            case .unsupported: break // fresh read-check below, no blind fallback
            }
        }

        guard keySafe else { return "unsafe-key-distance" }
        guard stillCurrent() else { return "context-changed" }
        let tAX = Stages.now()
        let before = AX.confirm(expected: fix.typed, charsAfter: charsAfter)
        Stages.record("apply: screen check before (AX read)", since: tAX)
        switch before {
        case false?: return "ax-mismatch"
        case nil:
            if direct || earlyText != nil {
                return "ax-unavailable"
            }
            // App hides its text; keys worked blind in the spike. But our own
            // dead-key composition can't be verified there, so don't go blind across it.
            let skip: String? = lock.withLock {
                guard let fi = buffer.index(of: first) else { return "token-moved" }  // a click reset the context
                return buffer.hasComposed(from: buffer.tokens[fi].start) ? "blind-composed" : nil
            }
            if let skip { return skip }
        case true?: break
        }
        guard stillCurrent() else { return "context-changed" }
        if let gate, !gate.canStartEdit() { return "return-deadline" }
        let base = lock.withLock { markedSeen }
        let tKeys = Stages.now()
        // The preflight, buffer update and undo all cover the full span.
        // Leave the common prefix in the field. Each retained character
        // saves one backspace and one typed character, without more arrows.
        let edit = TextBuffer.keyEdit(typed: fix.typed, fixed: fix.fixed)
        guard edit.oldLength <= length else { return "unsafe-key-distance" }
        let n = Keys.replace(oldLen: edit.oldLength, charsAfter: charsAfter, with: edit.replacement)
        waitMarked(base + n, until: gate?.deadline ?? .distantFuture)
        Stages.record("apply: synthetic keys sent+seen", since: tKeys)
        reflectEdit()
        if let gate, DispatchTime.now() + .milliseconds(25) >= gate.deadline {
            return "ok-unconfirmed-deadline"
        }
        usleep(20_000)
        guard frontApp == app, !SecureInput.isOn, !lock.withLock({ cancelRequested }) else {
            return "ok-unconfirmed-focus"
        }
        let tAX2 = Stages.now()
        let after = AX.confirm(expected: fix.fixed, charsAfter: charsAfter)
        Stages.record("apply: screen check after (AX read)", since: tAX2)
        let done = lock.withLock { appliedCount += 1; return appliedCount }
        if done % 25 == 0 { Stages.dump() }
        switch after {
        case true?: return "ok"
        case false?:
            // Neither the updated local buffer nor the helper's spliced
            // history can be trusted after a failed screen read-back.
            resetContext(why: "key edit unconfirmed")
            return "ok-unconfirmed-mismatch"
        case nil: return "ok-blind"
        }
    }

    private func undo() {
        let t0 = DispatchTime.now()
        let app = frontApp
        if opts.shadow || denied(app) { return }
        guard lock.withLock({
            guard !applying else { return false }
            applying = true
            cancelRequested = false
            return true
        }) else { return }
        usleep(30_000)
        var outcome = "nothing-to-undo"
        if let target = lock.withLock({ lastFix }) {
            // An undo gets exactly the same focus, token and AX checks as a
            // correction. Learn only when the inverse edit was applied.
            let inverse = BrainClient.Fix(typed: target.fixed, fixed: target.typed, posterior: 1)
            outcome = applyOne(target.first, target.last, inverse, app: app, gate: nil, undoing: true)
            if ["ok", "ok-direct", "ok-blind"].contains(outcome) {
                brain.learnUndo(typed: target.typed, fixed: target.fixed)
                refreshAfterUndo()
                Store.appendUndo(typed: target.typed.lowercased(), fixed: target.fixed.lowercased())
                outcome = "undone"
            }
        }
        _ = endHold()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        EventLog.write(["event": "undo", "app": app, "outcome": outcome, "ms": ms])
    }
}
