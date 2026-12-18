import Foundation

/// A single, already identified field. Offsets are UTF-16 units.
protocol DirectField {
    var isCurrent: Bool { get }
    var selection: NSRange? { get }
    var canWrite: Bool { get }
    func read(_ range: NSRange) -> String?
    func select(_ range: NSRange) -> Bool
    func replaceSelection(with fixed: String) -> Bool
}

enum DirectEdit {
    enum Result {
        case applied
        case unsupported  // no mutation attempted, fresh preflight required before using keys
        case mismatch     // no safe target
        case uncertain    // a selection or text write was attempted, never send keys here
    }

    static func replace(in field: DirectField, expected: String, fixed: String, charsAfter: Int) -> Result {
        let n = expected.utf16.count
        guard charsAfter >= 0, n > 0, !fixed.isEmpty,
              field.isCurrent, let caret = field.selection, caret.length == 0,
              caret.location >= n + charsAfter else { return .mismatch }
        let target = NSRange(location: caret.location - n - charsAfter, length: n)
        guard field.read(target) == expected else { return .mismatch }
        if target.location > 0 {
            guard let before = field.read(NSRange(location: target.location - 1, length: 1))?.last,
                  !before.isLetter, !before.isNumber, before != "_" else { return .mismatch }
        }
        guard field.canWrite else { return .unsupported }
        guard field.isCurrent, field.selection == caret else { return .mismatch }

        // Even a reported failure can have side effects. An AX success also
        // does not imply the app selected the range we requested.
        guard field.select(target), field.selection == target, field.read(target) == expected,
              field.isCurrent, field.selection == target else {
            if field.isCurrent && field.selection == target { _ = field.select(caret) }
            return .uncertain
        }
        let wrote = field.replaceSelection(with: fixed)
        let replacement = NSRange(location: target.location, length: fixed.utf16.count)
        guard field.isCurrent, field.read(replacement) == fixed else {
            if field.isCurrent && field.selection == target && field.read(target) == expected {
                _ = field.select(caret)
            }
            return .uncertain
        }
        let restored = NSRange(location: NSMaxRange(replacement) + charsAfter, length: 0)
        guard field.select(restored), field.selection == restored, field.isCurrent, wrote else { return .uncertain }
        return .applied
    }
}
