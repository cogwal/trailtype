# Trailtype for macOS

Two processes, no UI:

* `trailtype` (Swift): event tap → finished words → helper; applies fixes 2+
  words behind the cursor with synthetic keys, after a read-only Accessibility
  check that the target text is what we think it is (`docs/SPIKE-MACOS.md`).
* `trailtype-brain` (Rust, `engine/`): word-pair model + Hunspell dictionaries
  (EN/DE/NL) + small local LLM (Qwen3, llama.cpp on Metal). Started by the app
  over pipes, under `sandbox-exec` with all networking denied; restarted if it
  crashes (corrections pause meanwhile, typing is never affected).

```bash
./build.sh model        # once: word-pair model + dictionaries into ~/Library/Application Support/Trailtype
./build.sh llm          # once: Qwen3-1.7B (1.8 GB, SHA-256 checked); `./build.sh llm 0.6b` for the small one
./build.sh              # build dist/trailtype + dist/trailtype-brain
./test.sh               # offline queue and field tests
# Only with the user present, first in a scratch TextEdit document
dist/trailtype --span --shadow  # run the span helper without applying edits
dist/trailtype --span           # live span correction
```

The current correction path requires `--span`. Starting without this flag
selects the legacy decoder. The app requires Accessibility and the network
sandbox. Leave `--trace` off for normal use. It records text in a local
`decisions.jsonl` file, including surrounding words.

* **Timing** Once the target has a clear boundary, a verified edit can land
  while the next word is unfinished. The app checks the suffix through the
  caret and waits for whitespace if it cannot read the suffix. Slow apps
  keep the 300 ms pause. Synthetic edits leave matching prefixes in place.
* **Direct editing** is experimental. `--direct-textedit` enables it only in
  TextEdit, for both corrections and undo. The field, selection, text and
  restored caret are verified. Unsupported fields fall back to keys only
  before any AX mutation and after a fresh read-check. If a write is uncertain,
  Trailtype drops its context and never retries the same edit with keys.
* **Undo** double-tap Right Option. The undo is remembered
  (`learned-undos.tsv`) and that fix never happens again.
* **Return** has a 150 ms target from key-down, including up to 110 ms for
  the helper and a 40 ms reserve to edit and replay. Empty lines pass through.
  Late fixes are discarded when the line ends. Scheduling, Accessibility
  calls and an edit already in progress can exceed the target. A click or
  app switch during the hold cancels the old Return to avoid submitting a
  different field. All other held keys and key releases are replayed in order.
  Programmatic focus changes within an app can escape this check.
* **Excluded apps** include known terminals, code editors and password managers.
  Secure input is excluded. Add bundle IDs to `deny-apps.txt` (one per line).
* **Context is dropped** on clicks, arrows, Cmd/Ctrl shortcuts and app
  switches, so a fix is only made when the text since the caret last moved is
  known exactly. Dead keys (`"` + u → ü) are composed, not dropped.
* **Log** `~/Library/Logs/Trailtype/trailtype.jsonl`, outcomes only, never text.


Run `./test.sh` for offline regression tests with the macOS Command Line Tools.
The harness feeds in-memory events through the app queue and substitutes
in-memory implementations of the helper, field operations, storage and event
output. It never starts the event tap or posts keys to macOS.

After building, `./test.sh --pipe` adds a second pass with the real Swift
client and the network-denied Rust helper. It exercises paced typing and
bursts through a simulated field. The system keyboard and applications
receive no events. This pass needs the installed Qwen3 1.7B Q8 model.
