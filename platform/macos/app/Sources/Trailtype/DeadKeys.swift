import CoreGraphics
import Foundation

/// US International dead keys, composed the way the layout does it, so words
/// with umlauts and accents stay in the context instead of resetting it.
///
/// After a dead key, the next event usually reports the combined text already
/// ("ü", "'t"), but can also report the plain letter; both are handled. Table
/// and accent glyphs checked against com.apple.keylayout.USInternational-PC. Anything we are not sure
/// about (two dead keys in a row, a dead key before Return/Backspace/arrows)
/// still drops the context, which is always safe.
enum DeadKeys {
    /// The accent a key starts on US International, or nil if it isn't a dead key.
    /// 39 = quote key, 50 = grave/tilde key, 22 = 6 key (Shift = ^).
    static func accent(key: CGKeyCode, shift: Bool, option: Bool) -> Character? {
        if option { return nil }
        switch (key, shift) {
        case (39, false): return "'"
        case (39, true): return "\""
        case (50, false): return "`"
        case (50, true): return "~"
        case (22, true): return "^"
        default: return nil
        }
    }

    private static let table: [Character: [Character: Character]] = [
        "\"": ["a": "ä", "e": "ë", "i": "ï", "o": "ö", "u": "ü", "y": "ÿ",
               "A": "Ä", "E": "Ë", "I": "Ï", "O": "Ö", "U": "Ü", "Y": "Ÿ"],
        "'": ["a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú", "c": "ç",
              "A": "Á", "E": "É", "I": "Í", "O": "Ó", "U": "Ú", "C": "Ç"],
        "`": ["a": "à", "e": "è", "i": "ì", "o": "ò", "u": "ù",
              "A": "À", "E": "È", "I": "Ì", "O": "Ò", "U": "Ù"],
        "~": ["a": "ã", "o": "õ", "n": "ñ", "A": "Ã", "O": "Õ", "N": "Ñ"],
        "^": ["a": "â", "e": "ê", "i": "î", "o": "ô", "u": "û",
              "A": "Â", "E": "Ê", "I": "Î", "O": "Ô", "U": "Û"],
    ]

    /// What the layout inserts for an accent that doesn't combine: these two
    /// are not the ASCII characters (those come from accent + space).
    private static let glyphs: [Character: Character] = ["~": "\u{02DC}", "^": "\u{02C6}"]

    /// What the app receives for `accent` followed by `next` (the next key's
    /// text). `composed` is true when a new character was formed. Returns nil
    /// when unsure.
    static func compose(_ accent: Character, _ next: String) -> (text: String, composed: Bool)? {
        let glyph = glyphs[accent] ?? accent
        // Already combined by the system: "'t", or the accent alone for accent + space.
        if next == String(accent) || (next.count == 2 && next.first == glyph) { return (next, false) }
        guard next.count == 1, let c = next.first else { return nil }
        if let out = table[accent]?[c] { return (String(out), true) }
        if c == " " { return (String(accent), false) }        // accent alone
        if c.isLetter && !c.isASCII { return (next, true) }    // system already composed it
        if c.isASCII && (c.isLetter || c.isNumber || c.isPunctuation || c.isSymbol) {
            return (String(glyph) + next, false)               // "'" + "t" -> "'t"
        }
        return nil
    }
}
