import AppKit
import ApplicationServices
import SpikeCore

/// Events we post to edit text: the tap lets them through untracked.
let kOwnEventMarker: Int64 = 0x5454_0001
/// Self-test typing: treated as if the user typed it.
let kSelfTestMarker: Int64 = 0x5454_0002
/// The user's own keys, held during an edit and replayed after it.
let kReplayMarker: Int64 = 0x5454_0003

enum Method: String, CaseIterable { case ax, keys, auto }

struct Outcome {
    var outcome: String   // ok | fail | unverified | corrupt | corrupt-risk | skipped
    var reason: String
    var caretKept: Bool?
}

/// Apps where AX writes damage text. Gecko (Firefox, Zen) selects and inserts at
/// the wrong place, and its readback can still say "ok" (seen 2026-12-15).
func axWriteIsUnsafe(_ bundleID: String) -> Bool {
    ["org.mozilla.", "app.zen-browser."].contains { bundleID.hasPrefix($0) }
}

/// What the AX path can see in the focused field.
struct FieldView {
    let el: AXUIElement
    let caret: CFRange
    let target: CFRange
    let textAtTarget: String?
}

func viewField(_ p: Tracker.Pending) -> FieldView? {
    guard let el = AX.focusedElement(), let sel = AX.range(el), sel.length == 0 else { return nil }
    let target = CFRange(location: sel.location - p.charsAfter - p.length, length: p.length)
    guard target.location >= 0 else { return nil }
    return FieldView(el: el, caret: sel, target: target, textAtTarget: AX.text(el, in: target))
}

private var replLen: Int { (Tracker.replacement as NSString).length }

/// B. Accessibility: select the trigger range, set the selected text, restore caret.
func applyViaAX(_ p: Tracker.Pending) -> Outcome {
    guard let v = viewField(p) else { return Outcome(outcome: "fail", reason: "no caret via AX") }
    guard let before = v.textAtTarget else { return Outcome(outcome: "fail", reason: "text unreadable") }
    guard before == Tracker.trigger else {
        return Outcome(outcome: "skipped", reason: "text mismatch, did not edit")
    }
    guard AX.settable(v.el, kAXSelectedTextRangeAttribute) else {
        return Outcome(outcome: "fail", reason: "range not settable")
    }
    if AX.setRange(v.el, v.target) != .success { return Outcome(outcome: "fail", reason: "set range failed") }
    // Some apps accept the call but don't select the range (Gecko inserted the
    // text at the start of the field). Only write over a confirmed selection.
    guard selectionIs(v.target, text: Tracker.trigger, in: v.el) else {
        AX.setRange(v.el, v.caret)
        // If the caret isn't back, the user's next keys land in the wrong place.
        guard selectionIs(v.caret, text: nil, in: v.el) else {
            return Outcome(outcome: "corrupt-risk", reason: "set range not honoured, caret not restored", caretKept: false)
        }
        return Outcome(outcome: "fail", reason: "set range not honoured", caretKept: true)
    }
    let err = AXUIElementSetAttributeValue(v.el, kAXSelectedTextAttribute as CFString,
                                           Tracker.replacement as CFTypeRef)
    let delta = replLen - p.length
    AX.setRange(v.el, CFRange(location: v.caret.location + delta, length: 0))
    if err != .success {
        AX.setRange(v.el, v.caret)
        return Outcome(outcome: "fail", reason: "set text failed (\(err.rawValue))")
    }
    usleep(30_000)
    return verify(v, p)
}

/// Waits briefly for the app to report exactly this selection (and text, if given).
private func selectionIs(_ r: CFRange, text: String?, in el: AXUIElement) -> Bool {
    for _ in 0..<10 {
        if let now = AX.range(el), now.location == r.location, now.length == r.length,
           text == nil || AX.string(el, kAXSelectedTextAttribute) == text { return true }
        usleep(3_000)
    }
    return false
}

func verify(_ v: FieldView, _ p: Tracker.Pending) -> Outcome {
    let delta = replLen - p.length
    let after = AX.text(v.el, in: CFRange(location: v.target.location, length: replLen))
    let kept = AX.range(v.el).map { $0.location == v.caret.location + delta && $0.length == 0 }
    switch after {
    case Tracker.replacement?: return Outcome(outcome: "ok", reason: "verified", caretKept: kept)
    case Tracker.trigger?: return Outcome(outcome: "fail", reason: "app ignored the edit", caretKept: kept)
    case nil: return Outcome(outcome: "unverified", reason: "text unreadable after edit", caretKept: kept)
    default: return Outcome(outcome: "corrupt", reason: "unexpected text after edit", caretKept: kept)
    }
}

// MARK: - C. Synthetic keystrokes

private func post(_ key: CGKeyCode, down: Bool, flags: CGEventFlags = []) {
    let src = CGEventSource(stateID: .privateState)
    guard let e = CGEvent(keyboardEventSource: src, virtualKey: key, keyDown: down) else { return }
    e.flags = flags
    e.setIntegerValueField(.eventSourceUserData, value: kOwnEventMarker)
    e.post(tap: .cghidEventTap)
}

/// Posts key down+up `times` times; returns the number of keyDown events posted.
@discardableResult
private func tap(_ key: CGKeyCode, flags: CGEventFlags = [], times: Int = 1) -> Int {
    for _ in 0..<times {
        post(key, down: true, flags: flags)
        post(key, down: false, flags: flags)
    }
    return times
}

/// Types `s` as unicode key events. Returns the number of keyDown events posted.
@discardableResult
func typeUnicode(_ s: String, marker: Int64, gapMicros: UInt32 = 4_000) -> Int {
    let src = CGEventSource(stateID: .privateState)
    var n = 0
    for ch in s.utf16 {
        var c = ch
        for down in [true, false] {
            guard let e = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: down) else { continue }
            e.keyboardSetUnicodeString(stringLength: 1, unicodeString: &c)
            e.setIntegerValueField(.eventSourceUserData, value: marker)
            e.post(tap: .cghidEventTap)
        }
        n += 1
        usleep(gapMicros)
    }
    return n
}

let kLeft: CGKeyCode = 123, kRight: CGKeyCode = 124, kBackspace: CGKeyCode = 51

/// Walk the caret back past the later words, backspace over the trigger, type
/// the replacement, walk forward again.
/// Runs off the tap thread; the tap holds the user's keys meanwhile.
/// `waitDelivered(n)` blocks until the tap has seen n more of our keyDowns.
/// Edits only when AX confirms the target text, unless `allowBlind` (then the
/// tracker's own record of what was typed is the only check).
func applyViaKeys(_ p: Tracker.Pending, allowBlind: Bool, waitDelivered: (Int) -> Void) -> Outcome {
    let v = viewField(p)
    if let t = v?.textAtTarget {
        guard t == Tracker.trigger else { return Outcome(outcome: "skipped", reason: "text mismatch, did not edit") }
    } else if !allowBlind {
        return Outcome(outcome: "skipped", reason: "text unreadable; blind edit not allowed")
    }
    var n = 0
    n += tap(kLeft, times: p.charsAfter)
    // Backspace instead of Shift-select: shell line editors don't select.
    n += tap(kBackspace, times: p.length)
    n += typeUnicode(Tracker.replacement, marker: kOwnEventMarker, gapMicros: 1_000)
    n += tap(kRight, times: p.charsAfter)
    waitDelivered(n)
    usleep(40_000)  // let the app render the edit
    guard let v else { return Outcome(outcome: "unverified", reason: "blind: no AX readback in this app") }
    return verify(v, p)
}

/// US-ANSI virtual key codes, so the active layout (incl. dead keys) applies.
private let usKeyCodes: [Character: CGKeyCode] = [
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "o": 31, "u": 32,
    "i": 34, "p": 35, "l": 37, "j": 38, "'": 39, "k": 40, "n": 45, "m": 46, " ": 49,
]

/// Types `s` as real key presses (layout translation and dead keys apply),
/// marked as self-test so the tap tracks them like the user's own typing.
func typeKeys(_ s: String, marker: Int64) {
    let src = CGEventSource(stateID: .privateState)
    for ch in s {
        guard let code = usKeyCodes[ch] else { continue }
        for down in [true, false] {
            guard let e = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: down) else { continue }
            e.setIntegerValueField(.eventSourceUserData, value: marker)
            e.post(tap: .cghidEventTap)
        }
        usleep(8_000)
    }
}
