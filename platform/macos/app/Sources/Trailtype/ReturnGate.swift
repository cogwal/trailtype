import Foundation

/// One flush, one generation, one monotonic deadline from the tap. The
/// helper may also finish *before* the serial apply queue starts waiting.
/// Each flush gets its own semaphore so a late D cannot wake another line.
final class ReturnGate {
    enum Result { case ready, timedOut, cancelled }
    static let budgetMs = 150
    static let helperMs = budgetMs - 40    // reserve time for the edit and replay
    let generation: UInt64
    let app: String
    let start: DispatchTime
    let deadline: DispatchTime
    private let helperDeadline: DispatchTime
    private let signal = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var result: Result?

    init(generation: UInt64, app: String, start: DispatchTime = .now()) {
        self.generation = generation
        self.app = app
        self.start = start
        self.deadline = start + .milliseconds(Self.budgetMs)
        self.helperDeadline = start + .milliseconds(Self.helperMs)
    }

    var acceptsFixes: Bool {
        lock.withLock { result == nil && DispatchTime.now() < helperDeadline }
    }

    func finish(_ g: UInt64) {
        guard generation == g else { return }
        lock.withLock {
            guard result == nil else { return }
            result = .ready
            signal.signal()
        }
    }

    func cancel() {
        lock.withLock {
            result = .cancelled
            signal.signal()
        }
    }

    func wait() -> Result {
        _ = signal.wait(timeout: helperDeadline)
        return lock.withLock {
            if result != .cancelled && DispatchTime.now() >= helperDeadline { result = .timedOut }
            return result ?? .timedOut
        }
    }

    /// Don't start a transaction we are unlikely to finish. Once the first
    /// synthetic key is sent, we must finish the edit and restore the caret.
    func canStartEdit(now: DispatchTime = .now()) -> Bool {
        now <= helperDeadline
    }
}
