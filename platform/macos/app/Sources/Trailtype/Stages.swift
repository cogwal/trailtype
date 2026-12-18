import Foundation

/// Per-stage timings of the app side (microseconds), reported as count,
/// median, p95 and max. No text, only numbers. Dumped to stderr and the log
/// on exit and every 25 applied fixes.
enum Stages {
    private static let lock = NSLock()
    private static var samples: [String: [Double]] = [:]
    private static var counts: [String: Int] = [:]

    static func count(_ what: String) { lock.withLock { counts[what, default: 0] += 1 } }

    static func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

    static func record(_ stage: String, since start: UInt64) {
        let us = Double(now() &- start) / 1000
        lock.withLock { samples[stage, default: []].append(us) }
    }

    static func report() -> String {
        let (snap, cs) = lock.withLock { (samples, counts) }
        var out = String(format: "%-36@ %7@ %10@ %10@ %10@\n", "app stage (us)" as NSString, "n" as NSString,
                         "median" as NSString, "p95" as NSString, "max" as NSString)
        for k in snap.keys.sorted() {
            let s = snap[k]!.sorted()
            let q = { (p: Double) in s[Int((Double(s.count - 1) * p).rounded())] }
            out += String(format: "%-36@ %7d %10.0f %10.0f %10.0f\n", k as NSString, s.count, q(0.5), q(0.95), s.last!)
        }
        for k in cs.keys.sorted() { out += String(format: "%-36@ %7d\n", k as NSString, cs[k]!) }
        return out
    }

    static func dump() {
        let r = report()
        fputs(r, stderr)
        EventLog.write(["event": "stages", "report": r])
    }
}
