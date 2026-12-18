import AppKit
import ApplicationServices

/// Thin helpers over the Accessibility API.
enum AX {
    static func trusted(prompt: Bool) -> Bool {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        return AXIsProcessTrustedWithOptions([key: prompt] as CFDictionary)
    }

    static func focusedElement() -> AXUIElement? {
        if let el = focused(in: AXUIElementCreateSystemWide()) { return el }
        // WhatsApp and Telegram answer only when the app itself is asked.
        guard let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier else { return nil }
        return focused(in: AXUIElementCreateApplication(pid))
    }

    private static func focused(in parent: AXUIElement) -> AXUIElement? {
        var ref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(parent, kAXFocusedUIElementAttribute as CFString, &ref) == .success,
              let r = ref else { return nil }
        return (r as! AXUIElement)
    }

    static func string(_ el: AXUIElement, _ attr: String) -> String? {
        var ref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, attr as CFString, &ref) == .success else { return nil }
        return ref as? String
    }

    static func range(_ el: AXUIElement, _ attr: String = kAXSelectedTextRangeAttribute) -> CFRange? {
        var ref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, attr as CFString, &ref) == .success, let r = ref,
              CFGetTypeID(r) == AXValueGetTypeID() else { return nil }
        var out = CFRange()
        guard AXValueGetValue(r as! AXValue, .cfRange, &out) else { return nil }
        return out
    }

    @discardableResult
    static func setRange(_ el: AXUIElement, _ r: CFRange) -> AXError {
        var rr = r
        let v = AXValueCreate(.cfRange, &rr)!
        return AXUIElementSetAttributeValue(el, kAXSelectedTextRangeAttribute as CFString, v)
    }

    static func settable(_ el: AXUIElement, _ attr: String) -> Bool {
        var b: DarwinBoolean = false
        return AXUIElementIsAttributeSettable(el, attr as CFString, &b) == .success && b.boolValue
    }

    /// Text in a range via the parameterized attribute (works where AXValue is huge or absent).
    static func text(_ el: AXUIElement, in r: CFRange) -> String? {
        var rr = r
        let v = AXValueCreate(.cfRange, &rr)!
        var ref: CFTypeRef?
        if AXUIElementCopyParameterizedAttributeValue(
            el, kAXStringForRangeParameterizedAttribute as CFString, v, &ref) == .success,
           let s = ref as? String {
            return s
        }
        guard let whole = string(el, kAXValueAttribute) as NSString?,
              r.location >= 0, r.location + r.length <= whole.length else { return nil }
        return whole.substring(with: NSRange(location: r.location, length: r.length))
    }

    /// Chromium and Electron only build their AX tree when asked.
    static func wakeUpAppAX(pid: pid_t) {
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
    }
}
