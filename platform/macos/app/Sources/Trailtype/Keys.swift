import AppKit
import ApplicationServices
import Carbon

/// Events we post: the tap passes them through untracked.
let kOwnEventMarker: Int64 = 0x5454_1001
/// The user's own keys, held during an edit and replayed after it.
let kReplayMarker: Int64 = 0x5454_1003

enum AX {
    static var frontApp: String { NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "unknown" }

    static func focusedElement() -> AXUIElement? {
        let sys = AXUIElementCreateSystemWide()
        var ref: CFTypeRef?
        if AXUIElementCopyAttributeValue(sys, kAXFocusedUIElementAttribute as CFString, &ref) == .success, let r = ref {
            return (r as! AXUIElement)
        }
        // Some apps (WhatsApp, Telegram) only answer via their app element.
        guard let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier else { return nil }
        let app = AXUIElementCreateApplication(pid)
        if AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute as CFString, &ref) == .success, let r = ref {
            return (r as! AXUIElement)
        }
        return nil
    }

    static func caret(_ el: AXUIElement) -> CFRange? {
        var ref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, kAXSelectedTextRangeAttribute as CFString, &ref) == .success,
              let r = ref, CFGetTypeID(r) == AXValueGetTypeID() else { return nil }
        var out = CFRange()
        guard AXValueGetValue(r as! AXValue, .cfRange, &out) else { return nil }
        return out
    }

    static func text(_ el: AXUIElement, in r: CFRange) -> String? {
        var rr = r
        let v = AXValueCreate(.cfRange, &rr)!
        var ref: CFTypeRef?
        if AXUIElementCopyParameterizedAttributeValue(
            el, kAXStringForRangeParameterizedAttribute as CFString, v, &ref) == .success,
           let s = ref as? String {
            return s
        }
        var vref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, kAXValueAttribute as CFString, &vref) == .success,
              let whole = vref as? String else { return nil }
        let ns = whole as NSString
        guard r.location >= 0, r.location + r.length <= ns.length else { return nil }
        return ns.substring(with: NSRange(location: r.location, length: r.length))
    }

    /// Chromium and Electron only build their AX tree when asked.
    static func wakeUp(pid: pid_t) {
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
    }

    static func setCaret(_ el: AXUIElement, _ r: CFRange) -> Bool {
        var rr = r
        let v = AXValueCreate(.cfRange, &rr)!
        return AXUIElementSetAttributeValue(el, kAXSelectedTextRangeAttribute as CFString, v) == .success
    }

    private struct Field: DirectField {
        let element: AXUIElement
        let valid: () -> Bool

        var isCurrent: Bool {
            guard valid(), let current = AX.focusedElement() else { return false }
            return CFEqual(current, element)
        }

        var selection: NSRange? {
            guard let r = AX.caret(element) else { return nil }
            return NSRange(location: r.location, length: r.length)
        }

        var canWrite: Bool {
            for attr in [kAXSelectedTextRangeAttribute, kAXSelectedTextAttribute] {
                var settable = DarwinBoolean(false)
                guard AXUIElementIsAttributeSettable(element, attr as CFString, &settable) == .success,
                      settable.boolValue else { return false }
            }
            return true
        }

        func read(_ range: NSRange) -> String? {
            AX.text(element, in: CFRange(location: range.location, length: range.length))
        }

        func select(_ range: NSRange) -> Bool {
            AX.setCaret(element, CFRange(location: range.location, length: range.length))
        }

        func replaceSelection(with fixed: String) -> Bool {
            AXUIElementSetAttributeValue(element, kAXSelectedTextAttribute as CFString, fixed as CFString) == .success
        }
    }

    static func replaceDirect(expected: String, fixed: String, charsAfter: Int,
                              requireApp: String? = nil, valid: @escaping () -> Bool = { true }) -> DirectEdit.Result {
        guard let el = focusedElement() else { return .mismatch }
        if let app = requireApp {
            var pid: pid_t = 0
            guard AXUIElementGetPid(el, &pid) == .success,
                  NSRunningApplication(processIdentifier: pid)?.bundleIdentifier == app else { return .mismatch }
        }
        return DirectEdit.replace(in: Field(element: el, valid: valid),
                                  expected: expected, fixed: fixed, charsAfter: charsAfter)
    }

    /// Read-only check: is `expected` at [caret - charsAfter - len, len), and
    /// is it a whole word there, not the tail of a longer one?
    /// nil = the app doesn't expose its text (we can't check). A caret that
    /// rules the target out is false, not nil: never edit blind then.
    static func confirm(expected: String, charsAfter: Int) -> Bool? {
        guard let el = focusedElement(), let c = caret(el) else { return nil }
        guard c.length == 0 else { return false }  // a selection: our keys would replace it
        let len = (expected as NSString).length
        let loc = c.location - charsAfter - len
        guard loc >= 0 else { return false }
        guard let t = text(el, in: CFRange(location: loc, length: len)) else { return nil }
        guard t == expected else { return false }
        if loc > 0, let before = text(el, in: CFRange(location: loc - 1, length: 1))?.first,
           before.isLetter || before.isNumber || before == "_" { return false }
        guard let current = focusedElement(), CFEqual(el, current),
              let selection = caret(el), selection.length == 0, selection.location == c.location else {
            return false
        }
        return true
    }
}

enum Keys {
    /// Mark a held user event as ours to replay. Setting the field has no
    /// effect on an event that already carries a marker (text expanders, other
    /// tools); there the marker has to come from a new event source.
    static func replay(_ e: CGEvent) {
        defer { e.post(tap: .cghidEventTap) }
        e.setIntegerValueField(.eventSourceUserData, value: kReplayMarker)
        if e.getIntegerValueField(.eventSourceUserData) == kReplayMarker { return }
        let src = CGEventSource(stateID: .privateState)
        src?.userData = kReplayMarker
        e.setSource(src)
    }

    static let left: CGKeyCode = 123, right: CGKeyCode = 124, backspace: CGKeyCode = 51

    private static func post(_ key: CGKeyCode, down: Bool) {
        let src = CGEventSource(stateID: .privateState)
        guard let e = CGEvent(keyboardEventSource: src, virtualKey: key, keyDown: down) else { return }
        e.flags = []
        e.setIntegerValueField(.eventSourceUserData, value: kOwnEventMarker)
        e.post(tap: .cghidEventTap)
    }

    @discardableResult
    static func tap(_ key: CGKeyCode, times: Int) -> Int {
        for _ in 0..<max(0, times) { post(key, down: true); post(key, down: false) }
        return max(0, times)
    }

    @discardableResult
    static func type(_ s: String) -> Int {
        let src = CGEventSource(stateID: .privateState)
        var n = 0
        for unit in s.utf16 {
            var c = unit
            for down in [true, false] {
                guard let e = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: down) else { continue }
                e.flags = []
                e.keyboardSetUnicodeString(stringLength: 1, unicodeString: &c)
                e.setIntegerValueField(.eventSourceUserData, value: kOwnEventMarker)
                e.post(tap: .cghidEventTap)
            }
            n += 1
        }
        return n
    }

    /// Replace `oldLen` UTF-16 units that end `charsAfter` units before the
    /// caret with `replacement`, then return the caret. Returns keyDowns posted.
    static func replace(oldLen: Int, charsAfter: Int, with replacement: String) -> Int {
        var n = tap(left, times: charsAfter)
        n += tap(backspace, times: oldLen)
        n += type(replacement)
        n += tap(right, times: charsAfter)
        return n
    }
}

enum SecureInput {
    static var isOn: Bool { IsSecureEventInputEnabled() }
}
