import Foundation

func test(_ name: String, _ body: () -> Void) {
    body()
    print("ok  \(name)")
}

test("generation 0 waits for its own reply") {
    let gate = ReturnGate(generation: 0, app: "offline")
    gate.finish(1)
    precondition(gate.acceptsFixes)
    gate.finish(0)
    precondition(!gate.acceptsFixes)
    precondition(gate.wait() == .ready)
}

test("the deadline includes time already spent in the queue") {
    let gate = ReturnGate(generation: 2, app: "offline", start: .now() - .seconds(1))
    precondition(!gate.acceptsFixes)
    gate.finish(2)
    precondition(gate.wait() == .timedOut)
    precondition(!gate.canStartEdit())
}

test("cancellation during the wait wakes the worker") {
    let gate = ReturnGate(generation: 3, app: "offline")
    DispatchQueue.global().asyncAfter(deadline: .now() + .milliseconds(5)) { gate.cancel() }
    precondition(gate.wait() == .cancelled)
    precondition(!gate.acceptsFixes)
}

test("a missing or late D cannot stall or wake the next Return") {
    let gate = ReturnGate(generation: 4, app: "offline")
    precondition(gate.wait() == .timedOut)
    let elapsed = Double(DispatchTime.now().uptimeNanoseconds - gate.start.uptimeNanoseconds) / 1e6
    print("    missing D: \(elapsed) ms")
    precondition(elapsed >= 109 && elapsed < 250)
    let next = ReturnGate(generation: 5, app: "offline")
    gate.finish(4)
    next.finish(4)
    precondition(!gate.acceptsFixes && next.acceptsFixes)
    precondition(next.canStartEdit(now: next.deadline - .milliseconds(40)))
    precondition(!next.canStartEdit(now: next.deadline - .milliseconds(39)))
    next.finish(5)
    precondition(next.wait() == .ready)
}

test("a delayed span cannot address the next line, even with identical text") {
    let b = TextBuffer()
    b.reset(atWordStart: true)
    _ = b.type("hello wrold")
    let old = b.endLine()[0]
    precondition(b.isStandalone(index: 1))
    b.reset(atWordStart: true)
    _ = b.type("hello wrold ")
    precondition(b.index(of: old.id) == nil)
    let reopened = b.tokens.last!
    guard case let .kept(ids, _) = b.backspace() else { fatalError() }
    precondition(ids == [reopened.id] && b.index(of: reopened.id) == nil)
}

test("split and merge undo preserve later tokens, unfinished words and accents") {
    let b = TextBuffer()
    b.reset(atWordStart: true)
    _ = b.type("dasist ")
    _ = b.type("ü", composed: true)
    _ = b.type("ber heu")
    let tail = b.tokens[1]
    let ids = b.replaceSpan(first: 0, last: 0, with: "das ist")
    precondition(ids.count == 2 && b.text == "das ist über heu")
    precondition(b.composedOffsets == [8] && b.index(of: tail.id) == 2)
    let undo = b.replaceSpan(first: b.index(of: ids[0])!, last: b.index(of: ids[1])!, with: "dasist")
    precondition(undo.count == 1 && b.index(of: ids[0]) == nil)
    precondition(b.composedOffsets == [7] && b.index(of: tail.id) == 1)
    precondition(b.type("te ").tokens.first?.start == 12 && b.text == "dasist über heute ")
}

test("punctuation is not a boundary until the next space or Return") {
    let b = TextBuffer()
    b.reset(atWordStart: true)
    _ = b.type("repotr.")
    precondition(!b.isStandalone(index: 0))
    _ = b.type("txt ")
    precondition(!b.isStandalone(index: 0))
}

final class FakeField: DirectField {
    var text = "hello wrld 🐈"
    var selection: NSRange? = NSRange(location: 13, length: 0)
    var isCurrent = true
    var canWrite = true
    var loseFocus = false
    var wrongRange = false
    var rejectWrite = false
    var failAfterWrite = false
    var refuseRestore = false
    var selections = 0
    var writes = 0

    func read(_ range: NSRange) -> String? {
        guard NSMaxRange(range) <= text.utf16.count else { return nil }
        return (text as NSString).substring(with: range)
    }

    func select(_ range: NSRange) -> Bool {
        selections += 1
        if refuseRestore && range.length == 0 { return false }
        selection = wrongRange ? NSRange(location: 0, length: 1) : range
        if loseFocus { isCurrent = false }
        return true
    }

    func replaceSelection(with fixed: String) -> Bool {
        writes += 1
        if rejectWrite { return false }
        let range = selection!
        text = (text as NSString).replacingCharacters(in: range, with: fixed)
        selection = NSRange(location: range.location + fixed.utf16.count, length: 0)
        return !failAfterWrite
    }

    func correct() -> DirectEdit.Result {
        DirectEdit.replace(in: self, expected: "wrld", fixed: "world", charsAfter: 3)
    }
}

test("direct edit and inverse restore the UTF-16 caret across length changes") {
    let f = FakeField()
    precondition(f.correct() == .applied)
    precondition(f.text == "hello world 🐈" && f.selection == NSRange(location: 14, length: 0))
    let undo = DirectEdit.replace(in: f, expected: "world", fixed: "wrld", charsAfter: 3)
    precondition(undo == .applied && f.text == "hello wrld 🐈" && f.selection?.location == 13)
}

test("only unsupported fields with no attempted mutations allow fallback") {
    let f = FakeField()
    f.canWrite = false
    precondition(f.correct() == .unsupported && f.selections == 0)
    f.selection = NSRange(location: 1, length: 1)
    precondition(f.correct() == .mismatch && f.selections == 0)
    f.selection = NSRange(location: 13, length: 0)
    f.text = "helloxwrld 🐈"
    precondition(f.correct() == .mismatch && f.selections == 0)
}

test("wrong selection or loss of focus never writes or falls back to keys") {
    let f = FakeField()
    f.wrongRange = true
    precondition(f.correct() == .uncertain && f.writes == 0)
    let g = FakeField()
    g.loseFocus = true
    precondition(g.correct() == .uncertain && g.writes == 0)
}

test("a failed AX write restores the caret when the target is still selected") {
    let f = FakeField()
    f.rejectWrite = true
    precondition(f.correct() == .uncertain && f.writes == 1)
    precondition(f.text == "hello wrld 🐈" && f.selection == NSRange(location: 13, length: 0))
}

test("partial writes and refused caret restores never authorize retry") {
    let f = FakeField()
    f.failAfterWrite = true
    precondition(f.correct() == .uncertain && f.writes == 1)
    precondition(f.text == "hello world 🐈" && f.selection == NSRange(location: 14, length: 0))
    let g = FakeField()
    g.refuseRestore = true
    precondition(g.correct() == .uncertain && g.writes == 1)
}

test("engine flushes without paying the edit delay when no fix arrives") {
    let s = Session()
    s.type("hello")
    let start = DispatchTime.now()
    precondition(s.press(36))
    precondition(s.brain.lines.last == "F\t1")
    s.brain.onDone?(1)
    s.awaitReplay()
    let ms = Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e6
    print("    empty flush: \(ms) ms")
    precondition(Keys.events == ["replay 36"] && s.brain.lines.last == "R\t2")
}

test("engine ignores stale D and replays held typing once, after Return") {
    let s = Session()
    s.type("wrld")
    precondition(s.press(36) && s.press(0, text: "z"))
    s.brain.onDone?(0)
    s.fix()
    s.brain.onDone?(1)
    s.awaitReplay()
    precondition(Keys.events == ["replace 3 0 orld", "replay 36", "replay 0"])
    s.type("zz ")
    precondition(s.brain.lines.contains("P\t2\t3\tzzz"))
}

test("engine discards a timed-out fix even if the next line is identical") {
    let s = Session()
    s.type("wrld")
    let start = DispatchTime.now()
    precondition(s.press(36))
    s.awaitReplay()
    let ms = Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e6
    print("    timed-out flush through replay: \(ms) ms")
    precondition(ms >= 109 && ms < 300)
    s.type("wrld")
    s.fix()
    s.brain.onDone?(1)
    precondition(s.press(36))
    s.brain.onDone?(2)
    s.awaitReplay()
    precondition(Keys.events == ["replay 36", "replay 36"])
}

test("an already scheduled slow-app pause yields to the same Return batch") {
    let s = Session(app: "org.telegram.offline")
    s.type("wrld ok ")
    s.fix()
    precondition(s.press(36))
    s.brain.onDone?(1)
    s.awaitReplay()
    precondition(Keys.events == ["replace 3 4 orld", "replay 36"])
}

test("double Right Option inverts the exact applied span and teaches the helper once") {
    let s = Session()
    s.type("wrld ok ")
    s.fix()
    // Queue undo behind the pending batch.
    s.press(61, flags: .maskAlternate)
    s.press(61)
    s.press(61, flags: .maskAlternate)
    precondition(EventLog.undone.wait(timeout: .now() + .seconds(2)) == .success)
    precondition(Keys.events == ["replace 3 4 orld", "replace 4 4 rld"])
    precondition(s.brain.learned == ["wrld>world"])
    precondition(s.brain.lines.suffix(2) == ["R\t2", "C\t2\twrld ok "])
}

test("click cancels stale Return without swallowing held text or key releases") {
    let s = Session()
    s.type("wrld")
    precondition(s.press(36) && s.press(0, text: "z"))
    s.release(36)
    s.release(0)
    s.fix()
    s.click()
    s.awaitReplay()
    precondition(Keys.events == ["replay 0", "release 36", "release 0"])
    precondition(s.brain.lines.last == "R\t2")
}

test("a helper restart invalidates fixes but preserves Return in the same field") {
    let s = Session()
    s.type("wrld")
    precondition(s.press(36))
    s.fix()
    s.brain.onRestart?()
    s.awaitReplay()
    precondition(Keys.events == ["replay 36"])
    precondition(s.brain.lines.last == "R\t3")
}

test("front app change before activation notification drops only the stale Return") {
    let s = Session()
    s.type("wrld")
    precondition(s.press(76))
    s.release(76)
    s.fix()
    AX.frontApp = "offline.second"
    s.brain.onDone?(1)
    s.awaitReplay()
    precondition(Keys.events == ["release 76"])
    precondition(s.brain.lines.last == "R\t2")
}

test("denied and unidentified applications never feed text into the helper") {
    for app in ["unknown", "", "com.apple.Terminal", "com.1password.offline"] {
        let s = Session(app: app)
        s.type("offline test ")
        precondition(!s.press(36))
        precondition(s.brain.lines.allSatisfy { $0.hasPrefix("R\t") })
    }
}

test("secure input clears the word even on backspace and dead keys") {
    let s = Session()
    s.type("test ")
    let start = s.brain.lines.count
    SecureInput.isOn = true
    defer { SecureInput.isOn = false }
    s.press(51)
    s.press(39)
    s.type("sample ")
    precondition(!s.press(36))
    precondition(s.brain.lines.dropFirst(start).allSatisfy { $0.hasPrefix("R\t") })
}

test("a completed span can be repaired and undone before the next word ends") {
    let s = Session()
    s.type("wrld ok ne")
    let start = DispatchTime.now()
    s.fix()
    s.press(61, flags: .maskAlternate)
    s.press(61)
    s.press(61, flags: .maskAlternate)
    precondition(EventLog.undone.wait(timeout: .now() + .seconds(2)) == .success)
    let ms = Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e6
    print("    partial trailing word, including undo: \(ms) ms")
    precondition(Keys.events == ["replace 3 6 orld", "replace 4 6 rld"])
    precondition(s.brain.lines.suffix(2) == ["R\t2", "C\t2\twrld ok "])
    s.type("xt ")
    precondition(s.brain.lines.contains { $0.hasPrefix("P\t2\t") && $0.hasSuffix("\tnext") })
}

test("a partial file extension cannot trigger an earlier word edit") {
    let s = Session()
    s.type("wrld.tx")
    s.fix()
    s.type("t ")
    s.press(61, flags: .maskAlternate)
    s.press(61)
    s.press(61, flags: .maskAlternate)
    precondition(EventLog.undone.wait(timeout: .now() + .seconds(2)) == .success)
    precondition(Keys.events.isEmpty && s.brain.learned.isEmpty)
}

test("pending dead key prevents a repair from moving the caret") {
    let s = Session()
    s.type("wrld ok ")
    s.press(39, text: "\"", flags: .maskShift)
    s.fix()
    s.press(61, flags: .maskAlternate)
    s.press(61)
    s.press(61, flags: .maskAlternate)
    precondition(EventLog.undone.wait(timeout: .now() + .seconds(2)) == .success)
    precondition(Keys.events.isEmpty)
    s.press(61) // release the second Right Option before the next pair
    s.type("u ")
    s.press(61, flags: .maskAlternate)
    s.press(61)
    s.press(61, flags: .maskAlternate)
    precondition(EventLog.undone.wait(timeout: .now() + .seconds(2)) == .success)
    precondition(Keys.events == ["replace 3 6 orld", "replace 4 6 rld"])
}

test("an unreadable partial word defers the fix until a real boundary") {
    let s = Session()
    AX.confirmSuffix = { expected in
        precondition(expected == "wrld ok ne")
        return nil
    }
    defer { AX.confirmSuffix = nil }
    s.type("wrld ok ne")
    s.fix()
    s.press(61, flags: .maskAlternate)
    s.press(61)
    s.press(61, flags: .maskAlternate)
    precondition(EventLog.undone.wait(timeout: .now() + .seconds(2)) == .success)
    precondition(Keys.events.isEmpty)
    s.press(61)
    s.type("xt ")
    s.press(61, flags: .maskAlternate)
    s.press(61)
    s.press(61, flags: .maskAlternate)
    precondition(EventLog.undone.wait(timeout: .now() + .seconds(2)) == .success)
    precondition(Keys.events == ["replace 3 9 orld", "replace 4 9 rld"])
}

test("a mismatched suffix invalidates the early edit") {
    let s = Session()
    AX.confirmSuffix = { expected in
        precondition(expected == "wrld ok ne")
        return false
    }
    defer { AX.confirmSuffix = nil }
    s.type("wrld ok ne")
    s.fix()
    s.press(61, flags: .maskAlternate)
    s.press(61)
    s.press(61, flags: .maskAlternate)
    precondition(EventLog.undone.wait(timeout: .now() + .seconds(2)) == .success)
    precondition(Keys.events.isEmpty && s.brain.learned.isEmpty)
}

test("shorter key edits preserve every target and its inverse") {
    let words = ["", "a", "an", "the", "then", "groß", "große", "größer", "gof or", "go for",
                 "ab cd", "ab dc", "maar goed", "maagroed", "café", "cafe", "cafe\u{301}"]
    for typed in words {
        for fixed in words {
            let edit = TextBuffer.keyEdit(typed: typed, fixed: fixed)
            let ns = typed as NSString
            let result = ns.substring(to: ns.length - edit.oldLength) + edit.replacement
            precondition(result.utf8.elementsEqual(fixed.utf8))
            precondition(edit.oldLength + edit.replacement.utf16.count <= ns.length + fixed.utf16.count)
        }
    }
    precondition(TextBuffer.keyEdit(typed: "test", fixed: "tests") == (0, "s"))
    precondition(TextBuffer.keyEdit(typed: "goood", fixed: "good") == (2, "d"))
}

test("failed read-back discards both the edit history and stale proposals") {
    let s = Session()
    AX.failReadBack = true
    defer { AX.failReadBack = false }
    s.type("wrld ok ")
    s.fix()
    s.press(61, flags: .maskAlternate)
    s.press(61)
    s.press(61, flags: .maskAlternate)
    precondition(EventLog.undone.wait(timeout: .now() + .seconds(2)) == .success)
    precondition(s.brain.lines.last == "R\t2")
    precondition(Keys.events == ["replace 3 4 orld"] && s.brain.learned.isEmpty)
}
