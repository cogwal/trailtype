import AppKit
import InputMethodKit
import SpikeCore

// A. Input-method path. Installed as ~/Library/Input Methods/TrailtypeSpikeIM.app
// and selected as an input source. Every key passes through to the app
// unchanged (we return false); we only watch, and when "teh" is two words
// behind the cursor we ask the client to replace that range:
//     client.insertText("the", replacementRange: range)
// Outcomes go to the same results log as ttspike (method = "imk").

@objc(SpikeController)
final class SpikeController: IMKInputController {
    private let tracker = Tracker()
    private var scheduled = false
    private var deadKeyPending = false

    override func recognizedEvents(_ sender: Any!) -> Int {
        Int(NSEvent.EventTypeMask.keyDown.rawValue | NSEvent.EventTypeMask.leftMouseDown.rawValue)
    }

    override func activateServer(_ sender: Any!) { tracker.reset() }
    override func deactivateServer(_ sender: Any!) { tracker.reset() }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event, let client = sender as? (IMKTextInput & NSObjectProtocol) else { return false }
        if event.type != .keyDown { tracker.reset(); return false }
        if event.modifierFlags.contains(.command) || event.modifierFlags.contains(.control) {
            tracker.reset(); return false
        }
        switch event.keyCode {
        case 51 where event.modifierFlags.contains(.option): tracker.reset(); return false
        case 51: tracker.backspace(); return false
        case 36, 76, 117, 123, 124, 125, 126, 115, 119, 116, 121, 53, 48: tracker.reset(); return false
        default: break
        }
        // US International dead keys (' and "): drop context rather than guess
        // what the app finally inserts. 39 = quote key.
        if deadKeyPending { deadKeyPending = false; tracker.reset(); return false }
        guard let chars = event.characters, !chars.isEmpty, event.keyCode != 39 else {
            deadKeyPending = true; tracker.reset(); return false
        }
        tracker.typed(chars)
        if tracker.atBoundary, tracker.locate() != nil, !scheduled {
            scheduled = true
            // Let the boundary key reach the app first, then edit. The position
            // is recomputed at that moment (same thread, so no race).
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(25)) { [weak self] in
                guard let self else { return }
                self.scheduled = false
                if let p = self.tracker.locate() { self.apply(p, client: client) }
            }
        }
        return false  // never consume: the app gets every key as usual
    }

    private func apply(_ p: Tracker.Pending, client: IMKTextInput & NSObjectProtocol) {
        let app = client.bundleIdentifier() ?? "unknown"
        let t0 = DispatchTime.now()
        let sel = client.selectedRange()
        func done(_ outcome: String, _ reason: String, caretKept: Bool? = nil) {
            tracker.attempted(p, applied: outcome == "ok" || outcome == "unverified")
            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
            ResultLog.write(.init(app: app, method: "imk", outcome: outcome, reason: reason,
                                  latencyMs: ms, caretKept: caretKept))
        }
        guard sel.location != NSNotFound, sel.length == 0 else { return done("fail", "no caret from client") }
        let target = NSRange(location: sel.location - p.charsAfter - p.length, length: p.length)
        guard target.location >= 0 else { return done("fail", "target before start") }
        var actual = NSRange()
        let before = client.attributedSubstring(from: target)?.string
            ?? client.string(from: target, actualRange: &actual)
        guard let before else { return done("fail", "client text unreadable") }
        guard before == Tracker.trigger else { return done("skipped", "text mismatch, did not edit") }

        client.insertText(Tracker.replacement, replacementRange: target)

        let delta = (Tracker.replacement as NSString).length - p.length
        let newSel = client.selectedRange()
        let kept = newSel.location == sel.location + delta
        let check = NSRange(location: target.location, length: (Tracker.replacement as NSString).length)
        let after = client.attributedSubstring(from: check)?.string
        switch after {
        case Tracker.replacement?: done("ok", "verified", caretKept: kept)
        case Tracker.trigger?: done("fail", "client ignored replacementRange", caretKept: kept)
        case nil: done("unverified", "client text unreadable after edit", caretKept: kept)
        default: done("corrupt", "unexpected text after edit", caretKept: kept)
        }
    }
}

let connection = Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String
    ?? "com.cogwal.inputmethod.TrailtypeSpike_Connection"
let server = IMKServer(name: connection, bundleIdentifier: Bundle.main.bundleIdentifier!)
_ = server
NSApplication.shared.run()
