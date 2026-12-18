# macOS apply-path spike: results (2026-12-15)

Question: can Trailtype replace a word 2 words behind the cursor, silently and
correctly, in the apps Sander uses? Code: `platform/macos/spike/`.

Method: fixed trigger (`teh` + two more words → `the`), self-tests typed by the
tool plus Sander typing by hand for the input method; every result checked by
the tool's AX read-back **and** by Sander pasting the resulting text.
1–3 runs per app and method: this shows feasibility, not reliability.

| App | Synthetic keys (C) | Accessibility write (B) | Input method (A) |
|---|---|---|---|
| Claude desktop (Electron) | ✅ | ignored, no damage | ✅ incl. Cmd-Z |
| Zen (Gecko) | ✅ | ❌ **damaged text 4/4** (selection lands at wrong offsets) | fixes, but caret jumps |
| TextEdit (Cocoa) | ✅ | ✅ | ❌ no fix (target check raced the last space) |
| Telegram | ✅ | ✅ | not tested |
| WhatsApp | ✅ (slow app, ~500 ms hold) | skipped (text not exposed) | not tested |
| Ghostty | ✅ (blind: no read-back) | not possible | not tested |

Latency: 70–95 ms per fix (keys are held meanwhile), WhatsApp ~500 ms.
The tool's own verdict was wrong 3 times (Zen "ok" that was damage; WhatsApp and
Ghostty "fail/unverified" that were fine), so automatic verification is not
trustworthy everywhere; eyeball checks decided.

## Bugs found and fixed during the spike

Retry loop on failed triggers; Return/Enter not resetting context; clicks held
without their mouse-up; dead keys (`'`, `"` on US International) shifting
positions; Shift-select not working in shells (now Backspace); self-test
re-holding its own replayed keys; AX writes without confirming the selection;
Gecko AX writes (now deny-listed).

## Reading

* **Synthetic keys (C)** is the only path that worked in all six apps. Risks:
  typing held ~80–100 ms per fix, blind in terminals, app undo after a
  synthetic edit untested.
* **Accessibility (B)** is useful as a *read-only* safety check (is the target
  really `teh`?) where apps expose text, but as a writer it is unreliable and
  in Gecko dangerous.
* **Input method (A)** is the cleanest where it works (Claude incl. undo), but
  needs an input-source switch (dead keys still typed correctly with it active: `don't`, `"a`→ä), and failed or
  misbehaved in 2 of 3 apps tested.

## Next checks before building on it

1. Cmd-Z after a synthetic-key fix, per app (the one-key undo rule depends on it).
2. 20+ runs per app with varied sentences and real typing speed.
3. Ghostty policy: keep off by default (blind edits).
