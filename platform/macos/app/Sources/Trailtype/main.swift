import AppKit
import ApplicationServices

// trailtype – invisible typing assistant (macOS shell).
//
//   trailtype [--shadow] [--layout us-intl|us|de] [--no-llm] [--no-real] [--span] [--trace] [--brain PATH]
//
// --direct-textedit  try verified Accessibility replacement only in TextEdit
// --shadow  decide and log, but never change text
// --no-llm  decide with the word-pair model and dictionaries only
// --no-real LLM for misspelled words only, no real-word check
// --span    option C: flag suspicious words, dictionary suggestions, then a
//           constrained LLM rewrite of the 2-3 words around them (can repair
//           spaces: "tot ype" -> "to type"). No real-word check in this mode yet.
// --trace   log every decided word (word, best candidate, reason, timings) to
//           ~/Library/Logs/Trailtype/decisions.jsonl, for reviewing a test
// Undo the last fix: double-tap Right Option.
// Needs Accessibility permission for this binary (or the app launching it).
// Decisions run in the helper `trailtype-brain` (next to this binary), started
// with networking denied. Files: see Store.swift. Logs contain outcomes only.

var opts = Engine.Options()
var useLLM = true
var useReal = true
var trace = false
var span = false
var lineFix = false
var brainPath = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
    .deletingLastPathComponent().appendingPathComponent("trailtype-brain").path
var args = CommandLine.arguments.dropFirst().makeIterator()
while let a = args.next() {
    switch a {
    case "--direct-textedit": opts.directTextEdit = true
    case "--shadow": opts.shadow = true
    case "--layout": opts.layout = args.next() ?? opts.layout
    case "--no-llm": useLLM = false
    case "--no-real": useReal = false
    case "--trace": trace = true
    case "--span": span = true
    case "--line-fix": span = true; lineFix = true
    case "--brain": brainPath = args.next() ?? brainPath
    case "--ax-replace-test":
        // trailtype --ax-replace-test WORD FIXED: after 5 s, in the focused field,
        // replace the last WORD before the caret via Accessibility (no keys),
        // and report each step. For trying an app's support; types nothing.
        let word = args.next() ?? "", fixed = args.next() ?? ""
        fputs("focus the text field; replacing in 5 s\n", stderr)
        sleep(5)
        guard let el = AX.focusedElement(), let c = AX.caret(el) else { print("no focused element or caret"); exit(1) }
        let app = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "?"
        let start = max(0, c.location - 200)
        let before = AX.text(el, in: CFRange(location: start, length: c.location - start)) ?? ""
        print("app=\(app) caret=\(c.location)/\(c.length) before=\(before.debugDescription)")
        guard let r = before.range(of: word, options: .backwards) else { print("word not found before caret"); exit(1) }
        let after = (String(before[r.upperBound...]) as NSString).length
        let t0 = DispatchTime.now()
        let result = AX.replaceDirect(expected: word, fixed: fixed, charsAfter: after)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        usleep(200_000)
        let c2 = AX.caret(el)
        let now = AX.text(el, in: CFRange(location: start, length: max(0, (c2?.location ?? start) - start))) ?? ""
        print("result=\(result) ms=\(ms) caret=\(c2.map { "\($0.location)/\($0.length)" } ?? "?") after200ms=\(now.debugDescription)")
        exit(0)
    case "-h", "--help":
        print("usage: trailtype [--span] [--line-fix] [--trace] [--direct-textedit] [--shadow] [--layout us-intl|us|de] [--no-llm] [--brain PATH]")
        exit(0)
    default:
        fputs("unknown argument \(a)\n", stderr); exit(64)
    }
}

let trustKey = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
guard AXIsProcessTrustedWithOptions([trustKey: true] as CFDictionary) else {
    fputs("trailtype: grant Accessibility (System Settings › Privacy & Security › Accessibility), then start again\n", stderr)
    exit(2)
}
let fm = FileManager.default
guard fm.fileExists(atPath: Store.modelPath) else {
    fputs("trailtype: no model at \(Store.modelPath) (./build.sh model)\n", stderr); exit(1)
}
var brainArgs = ["--model", Store.modelPath, "--layout", opts.layout]
if fm.fileExists(atPath: Store.dictsPath + "/de_DE_frami.dic") { brainArgs += ["--dicts", Store.dictsPath] }
let llm = useLLM && fm.fileExists(atPath: Store.llmPath)
if llm { brainArgs += ["--llm", Store.llmPath] + (useReal ? ["--real"] : []) }
if span {
    guard llm, brainArgs.contains("--dicts") else {
        fputs("trailtype: --span needs the dictionaries and the LLM (./build.sh llm)\n", stderr); exit(1)
    }
    brainArgs += ["--span"]
    // Whole-line proposals run in the helper's staged mode, as on Windows:
    // Return waits at most 95 ms for the helper (ReturnGate allows 110).
    if lineFix { brainArgs += ["--staged", "--return-ms", "95", "--line-fix"] }
}
if trace { brainArgs += ["--trace", EventLog.url.deletingLastPathComponent().appendingPathComponent("decisions.jsonl").path] }

let brain = BrainClient(exe: brainPath, args: brainArgs)
guard brain.start() else { exit(1) }
let learned = Store.learnedUndos()
for (t, f) in learned { brain.learnUndo(typed: t, fixed: f) }

var signalSources: [DispatchSourceSignal] = []
let engine = Engine(brain: brain, options: opts)
engine.start()
fputs("trailtype running (shadow=\(opts.shadow), layout=\(opts.layout), llm=\(llm), span=\(span), line-fix=\(lineFix), learned undos=\(learned.count)). Undo: double-tap Right Option.\n", stderr)
// Ctrl-C / SIGTERM: print the app's and the helper's timing tables, then exit.
for sig in [SIGTERM, SIGINT] {
    signal(sig, SIG_IGN)
    let src = DispatchSource.makeSignalSource(signal: sig, queue: .main)
    src.setEventHandler { Stages.dump(); brain.shutdown(); exit(0) }
    src.resume()
    signalSources.append(src)
}
RunLoop.main.run()
