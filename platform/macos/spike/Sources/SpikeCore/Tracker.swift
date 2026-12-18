import Foundation

/// Follows what the user typed since the caret last moved, and spots the test
/// trigger: the word "teh" once at least two more words have been completed
/// after it ("teh cat sat " -> fix "teh", 2+ words behind the cursor; rule 1).
///
/// Only the last ~200 characters are kept, in memory, never logged.
/// Thread-safe: the event tap and the apply queue both use it.
public final class Tracker {
    public static let trigger = "teh"
    public static let replacement = "the"

    private var buf: [Character] = []
    private let lock = NSLock()
    public init() {}

    public func reset() { lock.withLock { buf.removeAll() } }

    public func typed(_ s: String) {
        lock.withLock {
            buf.append(contentsOf: s)
            if buf.count > 200 { buf.removeFirst(buf.count - 200) }
        }
    }

    public func backspace() { lock.withLock { if !buf.isEmpty { buf.removeLast() } } }

    /// A pending fix: the trigger ends `charsAfter` UTF-16 units before the caret.
    public struct Pending: Equatable {
        public let charsAfter: Int
        public let length: Int
    }

    private static let wordRE = try! NSRegularExpression(pattern: "\\p{L}+", options: [])

    /// The most recent trigger with at least two finished words after it, as
    /// of *now*. Call it again right before editing: the position moves as the
    /// user keeps typing.
    public func locate() -> Pending? {
        lock.withLock {
            let s = String(buf)
            let ns = s as NSString
            let ms = Tracker.wordRE.matches(in: s, range: NSRange(location: 0, length: ns.length))
            // A word is finished when something non-letter follows it.
            let finished = ms.filter { $0.range.location + $0.range.length < ns.length }
            guard finished.count >= 3 else { return nil }
            for i in stride(from: finished.count - 3, through: 0, by: -1) {
                let r = finished[i].range
                if ns.substring(with: r) == Tracker.trigger {
                    return Pending(charsAfter: ns.length - (r.location + r.length), length: r.length)
                }
            }
            return nil
        }
    }

    /// True right after a word boundary: the moment to look for a fix.
    public var atBoundary: Bool {
        lock.withLock {
            guard let last = buf.last else { return false }
            return last == " " || last == "\n" || last.isPunctuation
        }
    }

    /// Every trigger is tried once, whatever the outcome. On success the
    /// buffer shows the replacement; otherwise a same-length stand-in that no
    /// longer matches, so positions after it stay right.
    public func attempted(_ p: Pending, applied: Bool) {
        lock.withLock {
            let s = String(buf) as NSString
            let loc = s.length - p.charsAfter - p.length
            guard loc >= 0 else { return }
            let mark = applied ? Tracker.replacement : String(repeating: "x", count: p.length)
            buf = Array(s.replacingCharacters(in: NSRange(location: loc, length: p.length), with: mark))
        }
    }
}
