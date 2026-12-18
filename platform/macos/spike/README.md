# macOS apply-path spike (phase 2)

Question: can Trailtype replace a word 2 words behind the cursor, silently and
correctly, in the apps Sander uses? Three paths, measured per app:

| | path | binary |
|---|---|---|
| A | Input method: `insertText(_:replacementRange:)` | `TrailtypeSpikeIM.app` |
| B | Event tap + Accessibility: set selected range + selected text | `ttspike run ax` |
| C | Event tap + synthetic keys: arrows, shift-select, retype, arrows back | `ttspike run keys` |

The trigger is fixed and harmless: type `teh` followed by two more words, and
the spike changes `teh` to `the`. Every attempt is verified by reading the text
back (where the app exposes its text), and written to `~/Library/Logs/Trailtype/spike.jsonl` (app, method,
outcome, latency, caret kept). **No typed text is logged.** Before editing, the
spike checks that the text at the target is exactly `teh`; if not, it doesn't
touch anything. Where the text can't be read (terminals), the keys path only
edits with `--blind` (and in self-tests, which type their own sentence).

While an edit runs, keys you type are held and replayed afterwards in order;
the event tap runs on its own thread so our own edit keystrokes pass through.

```bash
./build.sh                 # needs Xcode command line tools
dist/ttspike probe         # what AX exposes in the focused field
dist/ttspike selftest ax com.apple.TextEdit    # types a test sentence into the focused
dist/ttspike selftest keys com.apple.TextEdit  # field after 3 s, only if that app is in front
dist/ttspike selftest ax com.apple.TextEdit --real-keys   # real key presses incl. a dead-key apostrophe
dist/ttspike run auto      # live: AX first, keys if AX fails
dist/ttspike report        # capability matrix
./build.sh install         # input method; then add "Trailtype Spike" as input source
```

Permissions: Accessibility for the terminal you run `ttspike` from. The input
method needs none, but has to be enabled as an input source.
