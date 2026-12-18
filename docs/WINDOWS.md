# Trailtype Live for Windows

Experimental, pending attended verification for [#1](https://github.com/cogwal/trailtype/issues/1).
Use a Windows 10/11 x64 desktop, .NET Framework 4.8, a CPU supporting
x86-64-v3 (including AVX2), and US-International (0409:00020409).
The per-user installer puts **Trailtype Preview** and **Trailtype Live**
side by side. Preview checks its own editor. Starting Live enables the
system-wide keyboard hook. Neither runs at login. There is no tray icon,
popup or elevation request. A session mutex prevents two live hooks.

| Action | Binding |
|---|---|
| Pause or resume immediately | Ctrl+Shift+F11 |
| Exit Live and release pending keys | Ctrl+Shift+F10 |
| Undo the last verified fix | Double-tap Right Alt within 350 ms |
| Use Right Ctrl instead | Launch with `--undo=right-ctrl` |
| Observe decisions without edits or holds | Launch with `--shadow` |

Tap twice without another key. Undo acts on release so AltGr chords
still type normally. A verified undo teaches a session-only veto via
`U`, rejects old proposals, then sends fresh read-only context. The app
never stores typed text or learned pairs. Native Ctrl+Z is controlled by
the target application and may undo individual synthetic keystrokes.

## Offline build and checks

From the repository root in PowerShell, with the CPU helper already built
and the language files in the installed Preview directory, run

```powershell
.\platform\windows\live\test.ps1
```

This compiles with Framework64 csc, runs the in-memory tests, compares
the keyboard table to System32's kbdusx.dll, and exercises the real Rust
pipe with synthetic text. The console test simulates a disconnect after an
undo and verifies the veto with a second real process. The in-memory tests
include 1,000 timed input streams (seeds 4711–5710, printed on failure),
partial and delayed delivery, hosted fields, and crash and hang limits.
Use `-UnitOnly` without the helper or data.
Use `-Helper`, `-Data` and `-OutDir` for alternative staging paths.
No hook, desktop UI, clipboard or system input is used. Generated binaries
default to the ignored `target\windows` directory. To stage the live exe
with a local copy of Preview's data and the repo helper for attended tests,
use a separate empty build directory, for example

```powershell
$data = "$env:LOCALAPPDATA\Programs\Trailtype Preview"
$out = "$PWD\target\windows"
.\platform\windows\live\test.ps1 -OutDir $out
Copy-Item "$data\model.ttlm","$data\dicts","$data\llm.gguf","$data\*.dll",engine\target\release\trailtype-brain.exe -Destination $out -Recurse -Force
$live = "$out\TrailtypeLive.exe"
(Start-Process $live -ArgumentList '--self-test' -WindowStyle Hidden -Wait -PassThru).ExitCode
```

Expect exit 0. Both installed clients also accept `--self-test`. Live
branches into the in-memory test before constructing any hook, UIA, or
input adapter. The Windows preview workflow builds the helper and data,
checks the model checksum, runs the same tests, builds the installer, then
silently installs, self-tests both clients and uninstalls on a CI runner.
The packaging script can download dependencies and install Inno Setup.
Keep that script on CI. To exercise a branch, run
`gh workflow run windows-preview.yml --ref windows-fast`.

## The helper on a Windows CPU

Both Windows apps pass `--staged` for the CPU optimizations in
[#2](https://github.com/cogwal/trailtype/issues/2). The Mac app keeps
serial decisions. Both paths use the same fixed dictionary hash seed so
that tied n-gram suggestions have a repeatable order across starts.

- **Two stages.** A space starts a decision with a 350 ms target
  (`--first-ms`). The first answer can leave the word undecided. The helper
  finishes it while the user types, including the constrained rewrite. A fix
  can therefore arrive after the space's `Q`. Both stages use the same 0.995
  gate (0.9995 for names). Time to a fix includes this extra wait.
- **Return.** The writer sends commands in order without waiting for replies.
  A queued `F` interrupts the current space between decodes. It preserves
  unfinished work and cached scores. A reset discards the old generation.
  The helper processes overlapping windows left to right, both in the
  background and at Return. A blocked word consults cached scores at its
  space. The helper prioritizes the earlier decision over speculative work.
  If that decision leaves the text unchanged, the helper can immediately
  resume the next word. An edit can trigger a new check of an unflagged
  neighbor. Splits and merges update pending
  positions. Independent windows keep newest-first priority, so Return
  checks the final window first when possible, without starting a new
  rewrite for it. Preview completes deferred work before `D`.
- **Live timing.** Live sends the key-down performance counter with `F`.
  The helper deducts elapsed time from a shared 95 ms target, including time
  queued behind a space. It checks estimated decode costs, uses batches of
  at most four tokens during typing and two at Return, and skips decisions
  that need a cold dictionary scan at Return. It cannot interrupt a running
  decode or dictionary scan. The target is an estimate. Live enforces its
  own 110 ms deadline and rejects proposals after `D` or the deadline.
- **Less work.** Left context, candidates and rewrite beams share a token
  tree in the KV cache (`engine/src/tree.rs`). The helper reuses decoded
  prefixes, skips unlikely continuations and stops when the result is
  settled. It saves the search steps of one interrupted rewrite, keyed by
  its exact left context and input. Upon resuming, it looks up the token
  paths again because the cache may have recycled nodes. In spare time it
  scores the newest word while the next is being typed.
- **Stale fixes.** Both clients require the current generation, known token
  ids and unchanged text. Live skips an ordinary late fix over 60 characters
  behind the caret. Preview has no distance limit.
- **CPU.** One AVX2 helper, one thread per physical core up to eight.
  `--threads N` overrides the thread count.
- **Another model.** Set the environment variable `TRAILTYPE_MODEL` to the full
  path of a GGUF file before starting Preview or Live. Without it, or if the
  file does not exist, they use `llm.gguf` (Qwen3 1.7B Q8_0).

`python scripts/check_windows_helper.py HELPER_FOLDER DATA_FOLDER` checks the
helper's readiness after a byte order mark, the synthetic fix before `D`,
clean exit at end of input and absence of a lingering process. CI runs it too.

## Windows replay results, 17 December 2026

**Mixed first-answer p95 and timed Return p95 passed. Five of eight timed
runs added an error.** Every run matched or exceeded the old count of
correct edits. On unrestricted mixed, first-answer p95 fell from 4571.912
to 428.702 and 413.892 ms. Fix p95 fell from 4663.135 to 1312.242 and
1397.743 ms, still above the 700 ms target. The first answer can defer
work. Overlapping windows still wait for earlier scores and rewrites,
even when the helper resumes interrupted searches.

Both pipelines used fixed dictionary suggestions, Qwen3 1.7B Q8_0 and
the 0.995 gate on an Intel Core Ultra 7 165U on AC power. The old AVX2
baseline used `40c9ecf` with the paced replay harness and default threads.
The two staged AVX2 rounds used `5da5fb2` and eight threads. On the Mac,
all tests passed at `5da5fb2` and default-mode corrections matched main
`bd61892` exactly on both mixed (401 errors) and fresh (429 errors).

Times are milliseconds. The run prefixes in the aggregate results are
`fixed-old`, `fixed1` and `fixed2`.

- `free` uses 120 ms per key and unlimited Return, as in Preview.
- `r80` and `r120` use 80 and 120 ms per key with `--return-ms 110`.
  These model Live. The staged helper uses a 95 ms target and caps space
  batches at four tokens instead of the unrestricted cap of 64.
- First answer and time to fix start at the key that completed the right
  context. The percentages use all key-to-fix samples, including replies
  the client discarded as late or unreachable. Right lost counts old
  correct spans missing from the new run at the same pace and limit.

| Set | Run | Right/wrong/false | First median/p95 | Fix median/p95 | ≤500 ms | ≤1000 ms | Return median/p95/max | Right lost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mixed-free | Old | 207/2/1 | 1233.737/4571.912 | 1009.580/4663.135 | 5.455% | 48.636% | 0.206/2887.909/6225.273 | – |
| mixed-free | New 1 | 211/2/1 | 107.181/428.702 | 136.963/1312.242 | 86.937% | 93.694% | 0.096/633.133/2050.118 | 1 |
| mixed-free | New 2 | 211/2/1 | 108.468/413.892 | 140.307/1397.743 | 87.387% | 93.694% | 0.096/638.253/2245.517 | 1 |
| mixed-r80 | Old | 149/1/0 | 1309.705/5072.988 | 1109.897/5032.234 | 4.545% | 44.091% | 0.210/3079.032/7906.132 | – |
| mixed-r80 | New 1 | 178/1/0 | 61.672/299.030 | 99.522/899.628 | 87.701% | 95.722% | 0.106/63.662/112.204 | 2 |
| mixed-r80 | New 2 | 177/1/1 | 63.575/300.175 | 100.727/1590.878 | 87.634% | 94.624% | 0.099/74.354/109.293 | 2 |
| mixed-r120 | Old | 167/1/0 | 1213.210/4462.677 | 994.612/4579.024 | 5.909% | 50.455% | 0.206/2727.588/6172.447 | – |
| mixed-r120 | New 1 | 180/1/1 | 64.656/297.941 | 98.359/983.864 | 87.368% | 95.263% | 0.106/64.656/94.472 | 2 |
| mixed-r120 | New 2 | 180/1/0 | 63.863/300.042 | 98.411/1677.416 | 87.831% | 93.651% | 0.106/63.559/96.939 | 2 |
| fresh-free | Old | 283/7/0 | 831.369/2168.599 | 708.712/1421.469 | 17.123% | 83.219% | 0.261/1209.401/4101.814 | – |
| fresh-free | New 1 | 285/7/0 | 42.350/343.518 | 2.659/363.988 | 98.299% | 99.320% | 0.103/368.930/1299.486 | 0 |
| fresh-free | New 2 | 283/7/0 | 39.529/340.660 | 2.604/357.429 | 97.945% | 98.973% | 0.107/360.233/1251.377 | 0 |
| fresh-r80 | Old | 229/4/0 | 835.270/2325.385 | 717.244/1461.595 | 14.041% | 82.534% | 1.101/1462.405/4100.525 | – |
| fresh-r80 | New 1 | 262/5/0 | 48.709/198.240 | 4.343/285.009 | 96.654% | 98.885% | 0.105/67.093/97.176 | 0 |
| fresh-r80 | New 2 | 264/5/0 | 48.658/196.456 | 5.029/281.938 | 96.679% | 98.893% | 0.100/61.475/92.733 | 0 |
| fresh-r120 | Old | 236/5/0 | 820.815/2210.319 | 706.411/1412.840 | 17.123% | 84.589% | 0.188/1227.642/3895.164 | – |
| fresh-r120 | New 1 | 263/6/0 | 35.119/191.141 | 2.671/199.040 | 98.524% | 99.262% | 0.100/62.581/129.184 | 0 |
| fresh-r120 | New 2 | 262/5/0 | 38.383/164.828 | 2.520/196.424 | 98.513% | 99.257% | 0.088/62.388/91.548 | 1 |

Return measures key-down to `D`, including queue time. The worst new timed
p95 was 74.354 ms. Two simulated Returns exceeded 110 ms in round one,
at 112.204 ms on mixed and 129.184 ms on fresh. Neither dropped a proposal.
Live enforces its own 110 ms deadline. Replay omits pipe delivery, app
scheduling, screen reads, edits and read-back. Expect slightly fewer
completed Return fixes in Live for either version.

### Edit comparison

Matched, added and removed counts are right/wrong/false against the old run
at the same pace and limit. Matching preserves case and duplicate counts
for each input, output, reference and verdict. Group A counts added errors
the old unrestricted run also made. Group B counts added errors absent
from all three old baselines. Both are wrong/false.

| Set | Run | Matched | Added | Removed | A wrong/false | B wrong/false |
|---|---|---:|---:|---:|---:|---:|
| mixed-free | New 1 | 206/2/1 | 5/0/0 | 1/0/0 | 0/0 | 0/0 |
| mixed-free | New 2 | 206/2/1 | 5/0/0 | 1/0/0 | 0/0 | 0/0 |
| mixed-r80 | New 1 | 147/1/0 | 31/0/0 | 2/0/0 | 0/0 | 0/0 |
| mixed-r80 | New 2 | 147/1/0 | 30/0/1 | 2/0/0 | 0/1 | 0/0 |
| mixed-r120 | New 1 | 165/1/0 | 15/0/1 | 2/0/0 | 0/1 | 0/0 |
| mixed-r120 | New 2 | 165/1/0 | 15/0/0 | 2/0/0 | 0/0 | 0/0 |
| fresh-free | New 1 | 283/7/0 | 2/0/0 | 0/0/0 | 0/0 | 0/0 |
| fresh-free | New 2 | 283/7/0 | 0/0/0 | 0/0/0 | 0/0 | 0/0 |
| fresh-r80 | New 1 | 229/4/0 | 33/1/0 | 0/0/0 | 1/0 | 0/0 |
| fresh-r80 | New 2 | 229/4/0 | 35/1/0 | 0/0/0 | 1/0 | 0/0 |
| fresh-r120 | New 1 | 236/5/0 | 27/1/0 | 0/0/0 | 0/0 | 1/0 |
| fresh-r120 | New 2 | 235/5/0 | 27/0/0 | 1/0/0 | 0/0 | 0/0 |

- Every missing correct mixed span became part of a larger correct span.
  Fresh lost one correct span in the second r120 run only.
- Group A contains four occurrences. The old deadline excluded a false edit
  on mixed (r80 round two and r120 round one) and a wrong edit on fresh
  (both r80 rounds). Finishing sooner exposed those errors.
- **Group B contains one wrong edit** on fresh r120 in round one. The
  helper changed only the first part of a split word. In isolation, the
  initial staged score of 0.994956304 triggered a rewrite, which reduced
  it to 0.987652681. Replaying 11 preceding inputs reproduced the error
  with the same 25 initial hypotheses, all fully scored. The score rose
  to 0.995046580, clearing the unchanged 0.995 gate and skipping rewrite.
  This confirms sensitivity to replay history even with fixed suggestions.
  The probe did not isolate the underlying numerical or cache effect.
  A follow-up could rescore marginal winners with a fresh context and
  the serial scorer before deciding whether to rewrite.

See the [aggregate results](../bench/windows/summary.tsv) for all runs.

### CPU load and model choice

These historical load and Q4 comparisons predate ordered windows, fixed
suggestions and resumable rewrites. They have not been repeated on this head.

With four busy processes on unrestricted mixed, old first/fix p95 were
5506.923/5506.925 ms (207/2/1). Eight threads gave 535.106/935.024 and
592.484/1014.873 (211/2/1 and 210/2/1). Ten gave 658.074/1347.779 and
643.317/1396.975 (212/2/1 twice). Keep the eight-thread cap. The idle
latency target does not hold under this load.

Each Q4 configuration ran once with the same staged settings.

| Set and pace | Run | Right/wrong/false | First median/p95 | Fix median/p95 | Return median/p95/max |
|---|---|---:|---:|---:|---:|
| mixed-free | Q4_K_M | 207/3/1 | 81.246/363.778 | 70.995/394.689 | 0.097/485.784/2438.099 |
| mixed-free | Q4_0 | 207/2/2 | 85.108/364.339 | 102.226/455.398 | 0.092/507.942/2208.988 |
| mixed-r80 | Q4_K_M | 187/1/2 | 59.807/322.898 | 65.920/440.263 | 0.098/94.183/171.088 |
| mixed-r80 | Q4_0 | 181/2/2 | 62.659/294.010 | 70.072/462.328 | 0.098/87.796/141.351 |
| fresh-free | Q4_K_M | 290/6/0 | 6.809/207.196 | 2.073/207.199 | 0.096/243.056/413.700 |
| fresh-free | Q4_0 | 284/6/0 | 17.696/237.645 | 2.360/237.649 | 0.103/262.333/441.985 |
| fresh-r80 | Q4_K_M | 270/5/0 | 28.533/127.787 | 2.544/132.164 | 0.099/81.273/100.514 |
| fresh-r80 | Q4_0 | 264/4/0 | 25.285/141.248 | 2.756/146.621 | 0.093/83.236/106.965 |

Keep **Q8_0** as the default. Both Q4 models cut mixed fix p95 below
500 ms but increased mixed errors. Q4_K_M was fastest on fresh and
recovered more right spans, but also failed Preview's synthetic self-test
twice (exit 22, posterior 0.994). Q4_0 and the missing-file fallback
passed. No confidence threshold was changed.

## How input is handled

- One Windows message pump owns the engine. The low-level keyboard and
  mouse callbacks check native focus, update bounded typing state and
  queue work. A message-only window wakes the pump for helper and UIA
  replies and urgent drains. The 5 ms WinForms timer covers deadlines and
  missed wakes. Its actual resolution depends on Windows scheduling.
  Model and pipe I/O run on another thread. Helper arguments
  and CPU settings are shared with Preview in `platform/windows/Brain.cs`.
  Only local pipes carry the text. No network client or tracing is enabled.
  Windows does not provide the Mac launcher's network sandbox here.
- The foreground window and its focused descendant can have different
  processes. Both must pass the image, window class and elevation checks.
  The foreground executable sets the pause, even for a hosted WebView.
  The focused thread sets the keyboard layout. UI Automation must report
  the focused process, stable runtime ID, keyboard focus, enabled state
  and explicit non-password status. Native password and read-only edit
  styles also block capture. Edit and Document require an explicitly
  writable ValuePattern or text range. Custom, Group, Pane and Text require
  a writable text range. Mixed or conflicting evidence blocks capture.
  Missing or ambiguous evidence disables capture. A single outstanding
  request bounds concurrency even when a provider hangs. Late answers
  cannot authorize a new operation. Discovery gets 500 ms, preflight 90 ms
  and read-back 80 ms, subject to tighter hold deadlines.
- The initial read takes at most 400 characters of left context. Only newly
  typed words receive editable token IDs. Starting inside a word skips the
  fragment. Backspace withdraws IDs or reopens a chunk. Navigation,
  shortcuts, clicks, foreground or focus changes, and unexplained native
  caret moves reset the generation. Native caret notifications within
  120 ms of typing can be ordinary typing and are filtered. The active
  buffer resets at 2,048 units. There is no per-key UIA polling.
- A proposal must address standalone, unchanged tokens. A collapsed
  TextPattern range must match through the caret, including any unfinished
  trailing word. An unreadable partial suffix defers to the next boundary.
  Windows also skips unreadable boundary edits, where the Mac has a blind
  fallback. No ValuePattern whole-document read or direct write. Recheck
  identity, hook health, modifiers and deadlines before insertion. Keep
  identical leading characters. Send tagged left, backspace, Unicode and
  right pairs in one batch. Only a matching read-back commits history.
  Failure clears context. Never retry a partially applied correction.
- Ordinary preflight allows typing to continue. Only the edit and read-back
  hold input. At 250 ms or 256 events the edit yields to replay. A physical
  Return shortens any hold to at most 110 ms from that key-down, including
  preflight, editing and read-back. The pump releases at the deadline even
  if `D` or a screen read is outstanding. Only fixes queued before `D`
  are eligible for the matching flush. A stale Return down is
  cancelled on a click or focus change. Each later Return is checked
  against its own focus. All physical edges, including modifier releases,
  queue behind earlier input even during pause, exit, failure or overflow.
  Each submission takes at most 256 events. Only an unaccepted tail can
  be resubmitted. Tagged delivery is checked separately from edit delivery.
  Live consumes its own F10/F11 hotkey edges and repeats immediately. They
  never reach the field. A foreign injected Return passes directly to
  avoid generating a submission on another program's behalf.
- A helper crash, a pipe operation stalled for 15 seconds or a 120-second
  startup timeout releases input and clears the typing context. Keyboard
  input passes normally during recovery. After one second Live attempts
  a fresh launch, resends session vetoes and rediscovers the field unless
  paused. Live exits if a fourth start would fall within one minute
  or if three consecutive launches time out. Launch and cleanup run
  off the hook thread. Old replies cannot revive a retired process.
- The pump replaces the low-level hooks every five seconds and before
  committing edits. A missing previous registration invalidates context.
  This requires no probe keystrokes. Dead keys and AltGr use a static
  layout table. No ToUnicode calls touch the destination's composition.
  A pending accent prevents edits. Unsupported layouts stay inactive.
- Only timing and count summaries are printed on exit when a parent
  console is available. The program writes no text logs or files.

## Exclusions and limits

The executable names and window classes in `Policy` in
`platform/windows/live/Screen.cs` are authoritative. They cover terminals
(including Windows Terminal, whose command line cannot be reliably verified),
code editors and IDEs, password managers, credential UI, remote desktops,
VM consoles and Preview. Unknown processes, higher privilege targets,
unsupported layouts and full-screen windows are excluded conservatively.
The full-screen heuristic looks for monitor coverage without a standard
caption or a maximised window state. Maximising with an auto-hidden or
absent taskbar is allowed. Custom frames can still fool this heuristic.
All other apps are
eligible if their focused field passes the checks. The pause table in the
same file uses 300 ms for WhatsApp and Telegram, 120 ms for Chrome and Edge,
80 ms for Word and 30 ms by default. These are provisional.

Windows cannot atomically lock UIA focus, caret and SendInput delivery.
A provider can misreport protection or focus, and virtual controls can
share one HWND. A programmatic caret jump to identical text can escape
detection. Missing TextPattern support, a stalled provider, rendered text
changes, unsupported characters, or over 60 trailing characters may prevent
a fix. Timing limits are checked on the message pump. OS scheduling can
delay replay. A missing replay acknowledgement for two seconds after
submission disables Live. Accepted events are never sent twice. If
Windows repeatedly refuses all input (at least four attempts over 250 ms),
Live exits and unsent events can be lost, including modifier releases.
A desktop switch or forced termination can also lose events. A partial
edit can leave the caret or field changed. The
hook never uses BlockInput and Windows removes it on process termination.
Offline tests cannot establish native delivery or model precision.
Keep release blocked until attended checks pass.

## Attended checklist

**Only with Sander present.** Close other Live instances. Use synthetic
text and disposable scratch fields only. Never open a chat or press Return
in a message field. Stop on any unexpected edit, missing or extra key,
modifier issue, caret error, or surprising delay. Use Ctrl+Shift+F10 to exit.

1. From the repo root, use the staged build below, or substitute
   `$live = "$env:LOCALAPPDATA\Programs\Trailtype Preview\TrailtypeLive.exe"`
   for the new installed build. Start shadow first.

   ```powershell
   $live = "$PWD\target\windows\TrailtypeLive.exe"
   Start-Process $live -ArgumentList '--shadow' -Wait
   ```

   In a new blank Notepad document, type `I thnik this works ` including
   the final space. Check that nothing changes. Test the toggle twice,
   exit with Ctrl+Shift+F10, then check the counters.
2. Run `Start-Process $live -ArgumentList '--field-test' -Wait`. Leave Caps
   Lock off and the test window focused. It types a fixed sample into its
   own field, checks text and caret, and displays results and timings.
   A physical key or loss of focus cancels the run. Close the window.
3. Run `Start-Process $live -Wait`. In a blank Notepad document repeat the
   sample three times. Verify the corrected word, exact caret and trailing
   text. Double-tap Right Alt, repeat and verify the session veto. Try
   dead quote plus U, AltGr+E, backspace, fast typing, repeated Return and
   moving focus during Return between two empty scratch fields. Verify
   no Return reaches a different field. Check native Undo separately.
   Hold both Shift keys, release one, type during a fix, then release the
   other. Repeat with Ctrl+Shift+F11 during a hold, resume, then try
   Ctrl+Shift+F10. Check order, repeats and that modifiers are released.
4. Restart Live for each fresh session to clear vetoes. Repeat in a blank
   Word document, an Edge or Chrome local page
   `data:text/html,<textarea autofocus></textarea><textarea></textarea>`,
   then a disposable non-chat Electron editor. Check selection, rapid
   focus changes, modifier releases, hold timings and any skipped edits.
   Compare restored, maximised and F11 full screen. Use an existing
   second monitor without a taskbar if available. Leave settings alone.
5. In shadow mode try a local page with a read-only field, a password
   input and an editable region, each in a fresh session. Use only a
   synthetic sample. Check that the first two produce no proposals.
   Repeat the editable test live in a disposable non-chat WebView2 or
   hosted UWP editor if available. Record skipped or unsupported fields.
6. With Preview closed and only this Live session running, verify an undo
   in Notepad. In Task Manager end only that session's trailtype-brain.exe.
   Check ordinary typing during recovery, a fresh correction and the
   earlier veto. Verify clean exit after repeated failures in a fresh
   session and that the keyboard still works.
7. In Windows Terminal verify exclusion using a harmless synthetic fragment.
   Clear it without executing it. Exit Live and confirm normal input.
   Record only app versions, counts, timing and pass/fail results.
