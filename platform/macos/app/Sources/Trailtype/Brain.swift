import Foundation

/// The decision engine runs in its own process (`trailtype-brain`: Rust core,
/// spelling dictionaries, local LLM). This class starts it with pipes, sends
/// finished tokens and reads fixes back. See engine/src/brain.rs for the
/// protocol. Typed text only ever travels through the pipe, in memory.
///
/// The helper is started under `sandbox-exec` with all networking denied, so
/// neither it nor anything it loads can open a connection.
final class BrainClient {
    struct Fix {
        let typed: String
        let fixed: String
        let posterior: Double
    }

    var onFix: ((UInt64, Int, Fix) -> Void)?
    /// Span mode: replace the text from token id a to token id b.
    var onSpan: ((UInt64, Int, Int, Fix) -> Void)?
    var onDone: ((UInt64) -> Void)?
    var onRestart: (() -> Void)?

    private let exe: String
    private let args: [String]
    private let writeQueue = DispatchQueue(label: "trailtype.brain.write")
    private let lock = NSLock()
    private var proc: Process?
    private var input: FileHandle?
    private var learned: [String] = []   // undo lines, re-sent after a restart
    private var starts: [Date] = []

    init(exe: String, args: [String]) {
        self.exe = exe
        self.args = args
        // Writing to a helper that just died must fail, not kill the app.
        signal(SIGPIPE, SIG_IGN)
    }

    /// Starts the helper. Returns false if it can't be launched.
    @discardableResult
    func start() -> Bool {
        let now = Date()
        let recent: Int = lock.withLock {
            starts = starts.filter { now.timeIntervalSince($0) < 60 } + [now]
            return starts.count
        }
        if recent > 3 {
            fputs("trailtype: helper keeps crashing; corrections are off until restart\n", stderr)
            EventLog.write(["event": "brain-gave-up"])
            return false
        }
        let p = Process()
        let sandbox = "/usr/bin/sandbox-exec"
        guard FileManager.default.isExecutableFile(atPath: sandbox) else {
            fputs("trailtype: network sandbox unavailable, corrections disabled\n", stderr)
            return false
        }
        p.executableURL = URL(fileURLWithPath: sandbox)
        p.arguments = ["-p", "(version 1)(allow default)(deny network*)", exe] + args
        let inPipe = Pipe(), outPipe = Pipe()
        p.standardInput = inPipe
        p.standardOutput = outPipe
        p.standardError = FileHandle.standardError   // load times and errors only, never text
        p.terminationHandler = { [weak self] proc in
            EventLog.write(["event": "brain-exit", "status": Int(proc.terminationStatus)])
            guard let self else { return }
            DispatchQueue.global().asyncAfter(deadline: .now() + 1) {
                if self.start() { self.onRestart?() }
            }
        }
        do { try p.run() } catch {
            fputs("trailtype: cannot start helper \(exe): \(error)\n", stderr)
            return false
        }
        let replay: [String] = lock.withLock {
            proc = p
            input = inPipe.fileHandleForWriting
            return learned
        }
        for l in replay { send(l, remember: false) }
        let reader = Thread { [weak self] in self?.read(outPipe.fileHandleForReading) }
        reader.name = "trailtype.brain.read"
        reader.start()
        return true
    }

    /// Close the helper's input so it prints its timing table and exits;
    /// terminate it if it hasn't after `timeout` seconds.
    func shutdown(timeout: TimeInterval = 2) {
        let p: Process? = lock.withLock {
            proc?.terminationHandler = nil
            try? input?.close()
            input = nil
            return proc
        }
        let deadline = Date().addingTimeInterval(timeout)
        while p?.isRunning == true && Date() < deadline { usleep(20_000) }
        if p?.isRunning == true { p?.terminate() }
    }

    func stop() {
        lock.withLock {
            proc?.terminationHandler = nil
            proc?.terminate()
            proc = nil
        }
    }

    /// Queue one protocol line. Never blocks the caller.
    func send(_ line: String, remember: Bool = false) {
        if remember { lock.withLock { learned.append(line) } }
        let data = Data((line + "\n").utf8)
        writeQueue.async { [weak self] in
            guard let self else { return }
            let h = self.lock.withLock { self.input }
            try? h?.write(contentsOf: data)
        }
    }

    func learnUndo(typed: String, fixed: String) {
        send("U\t\(typed)\t\(fixed)", remember: true)
    }

    private func read(_ h: FileHandle) {
        var buf = Data()
        while true {
            let chunk = h.availableData
            if chunk.isEmpty { return }  // helper gone; terminationHandler restarts it
            buf.append(chunk)
            while let nl = buf.firstIndex(of: 0x0A) {
                let line = String(decoding: buf[buf.startIndex..<nl], as: UTF8.self)
                buf.removeSubrange(buf.startIndex...nl)
                handle(line)
            }
        }
    }

    private func handle(_ line: String) {
        let f = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
        switch f.first {
        case "X" where f.count == 6:
            guard let g = UInt64(f[1]), let id = Int(f[2]), let p = Double(f[5]) else { return }
            onFix?(g, id, Fix(typed: f[3], fixed: f[4], posterior: p))
        case "S" where f.count == 7:
            guard let g = UInt64(f[1]), let a = Int(f[2]), let b = Int(f[3]), let p = Double(f[6]) else { return }
            onSpan?(g, a, b, Fix(typed: f[4], fixed: f[5], posterior: p))
        case "D" where f.count == 2:
            if let g = UInt64(f[1]) { onDone?(g) }
        default:
            break
        }
    }
}
