import Foundation

/// What the user typed since the caret last moved, split into tokens the
/// same way the decoder's tokenizer does (word runs with an optional
/// `'suffix`, single punctuation characters, whitespace as separator).
///
/// Lives in memory only and is never logged. Offsets are UTF-16 units, the
/// unit Accessibility uses.
final class TextBuffer {
    struct Token {
        var text: String
        var start: Int   // UTF-16 offset in the buffer
        var length: Int  // UTF-16 length
        var id: Int      // stable id the helper uses (indices shift after a multi-word fix)
        var end: Int { start + length }
    }

    private var nextId = 0
    private func newId() -> Int { nextId += 1; return nextId }

    /// Index of the token with this id, if it is still in the buffer.
    func index(of id: Int) -> Int? { tokens.firstIndex { $0.id == id } }

    private(set) var text = ""
    private(set) var tokens: [Token] = []   // finished tokens, in order
    private var current = ""                 // word being typed (unfinished)
    private var currentStart = 0
    /// False until we know we are at the start of a word. After a click, an
    /// arrow or a dead key the next letters may continue a word we can't see
    /// ("f" + dead key + "ürs"), and "fixing" that fragment would damage it.
    private var synced = false
    /// Return was pressed (and is being held): the end of the text counts as
    /// the end of a word.
    private(set) var lineEnded = false
    /// UTF-16 offsets of characters we composed from dead keys. If the app's
    /// text can't be read back, edits across these are skipped.
    private(set) var composedOffsets: [Int] = []

    var length: Int { (text as NSString).length }
    var endsWithWhitespace: Bool { text.last?.isWhitespace ?? false }

    /// True right after a reset that lost track of the caret: the text before
    /// it may be read from the screen once, before the next typed character.
    private(set) var needsSeed = false

    /// `atWordStart`: the caret is known to be at a fresh start (after Return).
    func reset(atWordStart: Bool = false) {
        text = ""; tokens = []; current = ""; currentStart = 0
        synced = atWordStart; lineEnded = false; composedOffsets = []
        needsSeed = !atWordStart
    }

    func seedSkipped() { needsSeed = false }

    /// Start from `before`, the text before the caret as the app shows it.
    /// `fromStart`: it begins at the start of the field (else its first,
    /// maybe cut, word is left out). Returns the context for the helper: the
    /// finished part, without the word the caret is in (that one is typed on
    /// and sent as a token later). Its tokens get ids the helper never sees.
    func seed(_ before: String, fromStart: Bool) -> String {
        reset(atWordStart: fromStart)
        needsSeed = false
        _ = type(before)
        return finishedContext
    }

    /// The unfinished word will be sent once, in full, when it closes.
    var finishedContext: String {
        let end = current.isEmpty ? length : currentStart
        return (text as NSString).substring(to: end)
    }

    private static func isWordChar(_ c: Character) -> Bool {
        c.isLetter || c.isNumber || c == "_"
    }

    /// Feed typed characters. Returns the tokens that became finished, and
    /// whether whitespace was typed (a word boundary the helper needs to know).
    /// `composed`: the first character came from a dead key.
    func type(_ s: String, composed: Bool = false) -> (tokens: [Token], space: Bool) {
        var finished: [Token] = []
        var space = false
        lineEnded = false
        needsSeed = false
        if composed && synced { composedOffsets.append(length) }
        for c in s {
            if !synced {
                // Everything is measured back from the caret, so text before
                // the first whitespace can simply be left out.
                if c.isWhitespace { synced = true }
                continue
            }
            let before = length
            text.append(c)
            if TextBuffer.isWordChar(c) {
                if current.isEmpty { currentStart = before }
                current.append(c)
            } else {
                if !current.isEmpty {
                    finished.append(finishCurrent())
                }
                if c.isWhitespace {
                    space = true
                } else {
                    let t = Token(text: String(c), start: before, length: (String(c) as NSString).length, id: newId())
                    tokens.append(t)
                    finished.append(t)
                }
            }
        }
        return (finished, space)
    }

    /// Return pressed: finish the word being typed. Returns finished tokens.
    func endLine() -> [Token] {
        guard synced else { return [] }
        lineEnded = true
        return current.isEmpty ? [] : [finishCurrent()]
    }

    /// True if a composed character sits at or after UTF-16 offset `from`.
    func hasComposed(from: Int) -> Bool { composedOffsets.contains { $0 >= from } }

    private func finishCurrent() -> Token {
        let t = Token(text: current, start: currentStart, length: (current as NSString).length, id: newId())
        tokens.append(t)
        current = ""
        return t
    }

    enum Backspace {
        /// Still in sync. `withdrawn`: finished tokens that are being retyped
        /// (the helper must forget them). `reopen`: the caret touches the last
        /// finished token, so the next token joins its chunk.
        case kept(withdrawn: [Int], reopen: Bool)
        /// Deleted past what we know: the context is gone.
        case reset
    }

    /// Backspace. Deleting into a finished word reopens it ("hello wrold" ->
    /// "hello wr" + "old" retyped) instead of dropping the context.
    func backspace() -> Backspace {
        guard synced, let last = text.last else { reset(); return .reset }
        if !current.isEmpty {
            current.removeLast()
            text.removeLast()
            composedOffsets.removeAll { $0 >= length }
            return .kept(withdrawn: [], reopen: false)
        }
        var withdrawn: [Int] = []
        if last.isWhitespace {
            text.removeLast()
        } else {
            // The last finished token ends here (punctuation, or a word
            // finished by Return): take it back, minus this character.
            guard let t = tokens.last, t.end == length else { reset(); return .reset }
            tokens.removeLast()
            withdrawn.append(t.id)
            text.removeLast()
            if let c = t.text.last, TextBuffer.isWordChar(c), t.text.count > 1 {
                current = String(t.text.dropLast())
                currentStart = t.start
            }
        }
        composedOffsets.removeAll { $0 >= length }
        if current.isEmpty, let c = text.last, !c.isWhitespace {
            guard let t = tokens.last, t.end == length else { reset(); return .reset }
            if TextBuffer.isWordChar(c) {
                // touching a finished word: typing on extends it, so retype it
                tokens.removeLast()
                withdrawn.append(t.id)
                current = t.text
                currentStart = t.start
            }
        }
        // Does the text before the word being typed touch a finished token?
        let prefixEnd = current.isEmpty ? length : currentStart
        var reopen = false
        if prefixEnd > 0, let c = (text as NSString).substring(to: prefixEnd).last, !c.isWhitespace {
            guard tokens.last?.end == prefixEnd else { reset(); return .reset }
            reopen = true
        }
        return .kept(withdrawn: withdrawn, reopen: reopen)
    }

    /// Token `back` positions from the last finished one (0 = last).
    func token(back: Int) -> Token? {
        let i = tokens.count - 1 - back
        return i >= 0 && i < tokens.count ? tokens[i] : nil
    }

    func indexOf(back: Int) -> Int? {
        let i = tokens.count - 1 - back
        return i >= 0 && i < tokens.count ? i : nil
    }

    /// UTF-16 units between the end of token `i` and the end of the buffer.
    func charsAfter(index i: Int) -> Int { length - tokens[i].end }

    /// True if token `i` is a whole word in running text: whitespace or an
    /// opening bracket/quote before it, and only punctuation up to the next
    /// whitespace. Rules out file names, domains, paths and identifiers.
    func isStandalone(index i: Int) -> Bool { isStandalone(first: i, last: i) }

    /// Same for the text from token `first` to token `last`.
    func isStandalone(first: Int, last: Int) -> Bool {
        let ns = text as NSString
        if let b = ns.substring(to: tokens[first].start).last, !b.isWhitespace, !"([{\"'“„‚‘«".contains(b) { return false }
        for c in ns.substring(from: tokens[last].end) {
            if c.isWhitespace { return true }
            if TextBuffer.isWordChar(c) || "/\\@".contains(c) { return false }
        }
        return lineEnded  // not followed by whitespace yet, unless Return is pending
    }

    /// The text from the start of token `first` to the end of token `last`.
    func span(first: Int, last: Int) -> String {
        let s = tokens[first].start
        return (text as NSString).substring(with: NSRange(location: s, length: tokens[last].end - s))
    }

    /// Keep a byte-identical prefix at a grapheme boundary. The caller
    /// checks that a unit of UTF-16 corresponds to one arrow or backspace.
    static func keyEdit(typed: String, fixed: String) -> (oldLength: Int, replacement: String) {
        var before = typed[...], after = fixed[...]
        while let a = before.first, let b = after.first, a.utf8.elementsEqual(b.utf8) {
            before.removeFirst()
            after.removeFirst()
        }
        return (before.utf16.count, String(after))
    }

    /// Reflect an applied multi-word edit: tokens `first`...`last` (and the
    /// spaces between them) now read `replacement`, which is split into new
    /// tokens with new ids. Returns the new ids.
    func replaceSpan(first: Int, last: Int, with replacement: String) -> [Int] {
        guard first <= last, last < tokens.count else { return [] }
        let s = tokens[first].start, e = tokens[last].end
        let ns = text as NSString
        text = ns.replacingCharacters(in: NSRange(location: s, length: e - s), with: replacement)
        let delta = (replacement as NSString).length - (e - s)
        var new: [Token] = []
        var cur = "", curStart = s, off = s
        func flush() {
            if !cur.isEmpty {
                new.append(Token(text: cur, start: curStart, length: (cur as NSString).length, id: newId()))
                cur = ""
            }
        }
        for c in replacement {
            let l = (String(c) as NSString).length
            if TextBuffer.isWordChar(c) {
                if cur.isEmpty { curStart = off }
                cur.append(c)
            } else {
                flush()
                if !c.isWhitespace { new.append(Token(text: String(c), start: off, length: l, id: newId())) }
            }
            off += l
        }
        flush()
        tokens.replaceSubrange(first...last, with: new)
        for j in (first + new.count)..<tokens.count { tokens[j].start += delta }
        composedOffsets = composedOffsets.compactMap { $0 >= e ? $0 + delta : ($0 < s ? $0 : nil) }
        if !current.isEmpty { currentStart += delta }
        return new.map(\.id)
    }

    /// Reflect an applied edit: token `i` now reads `replacement`.
    /// Does nothing if the context was reset meanwhile (a click during the edit).
    func replace(index i: Int, with replacement: String) {
        guard i < tokens.count else { return }
        let t = tokens[i]
        let ns = text as NSString
        text = ns.replacingCharacters(in: NSRange(location: t.start, length: t.length), with: replacement)
        let newLen = (replacement as NSString).length
        let delta = newLen - t.length
        tokens[i].text = replacement
        tokens[i].length = newLen
        for j in (i + 1)..<tokens.count { tokens[j].start += delta }
        composedOffsets = composedOffsets.map { $0 >= t.end ? $0 + delta : $0 }
        if !current.isEmpty { currentStart += delta }
    }
}
