# Trailtype — handoff for autonomous work

> **Update, 16 December 2026** · Read [the overnight results and next backlog](NIGHT.md)
> for current defaults, timings and test limits. The figures and open items
> below are the starting snapshot. The unattended rules still apply.

Written 2026-12-15 23:10 (Europe/Rome) for an agent (e.g. Codex with computer use)
that continues overnight on Sander's Mac. Read this whole file first. It is the
single source of truth for the current state; older docs (PLAN.md, EVAL.md,
decisions/) give background.

## 1. What Trailtype is

An invisible typing assistant for macOS (Windows later). While you type, it
fixes typos in the 2–3 words **behind** the cursor, only when it is very sure,
in any app. Hard rules:

- **Local only.** No keystroke or text ever leaves the machine. The helper runs
  under `sandbox-exec` with networking denied. Never add telemetry, never call
  a cloud API with typed text.
- **High precision over recall.** A wrong fix is far worse than a missed one.
  Ship bar: **≥ 99.5 % precision** on Sander's own typing, ≤ 0.1 false fixes per
  1,000 clean words. Current: ~97 %. Do not lower the gate to buy recall
  without an eval that shows precision holds.
- **One key undoes a fix** (double-tap Right Option). **No UI**, no popups.
- Sander types fast, mixes **English, German and Dutch** (often mid-sentence),
  on a **US-International** layout (umlauts via dead key `"` + letter).
  Typical slips: dropped/swapped letters, split/merged words ("tot ype",
  "gof or", "maagroed" = "maar goed"), wrong neighbour key.

## 2. Architecture (what runs where)

```
keyboard ─► Swift app (platform/macos/app)          ─pipe─►  trailtype-brain (Rust, engine/)
            CGEvent tap: captures keys, keeps a               span corrector: flags suspicious
            TextBuffer of the current text, sends             words, builds hypotheses, scores
            finished tokens; applies fixes with               them with keystroke model + local
            synthetic keys (left arrows, delete,              LLM (llama.cpp, Metal) + Hunspell
            retype, right arrows) after an AX read-check      dictionaries; answers with fixes
```

- **Core** (`core/`): Rust, no deps. Keyboard/channel model (`channel.rs`: how
  likely typed keys are given an intended word), word-frequency model
  (`model.rs`, file `model.ttlm`, exported by `proto/trailtype/export.py`).
- **Engine** (`engine/`): `span.rs` = the corrector (option C, the current one),
  `span_brain.rs` = its pipe protocol, `lib.rs` = `LlamaScorer` (llama.cpp
  bindings, batched scoring, constrained beam) + `Dicts` (Hunspell EN/DE/NL
  via spellbook). Binaries: `trailtype-brain` (the helper), `tt-span` (offline
  eval). The older word-by-word decoder (`brain.rs`, non-`--span` mode) is
  legacy; don't invest in it.
- **App** (`platform/macos/app/Sources/Trailtype/`): `Engine.swift` (event tap,
  apply queue, undo), `TextBuffer.swift` (tokens with stable ids), `Brain.swift`
  (helper process + protocol), `Keys.swift` (AX read/write, synthetic keys),
  `Stages.swift` (timing + counters), `Store.swift` (paths, logs).
- **Python** (`proto/`): the original prototype. Reference only now. Sander
  decided: build in Rust, measure on the Mac.

### How a fix is decided (engine/src/span.rs)

1. **Flag** a word (`flagged`): unknown in the detected language's dictionary,
   punctuation inside a word ("Let;a"), a suspicious short word ("ar", lone
   "s"; also capitalised at a sentence start), etc. Unflagged words cost
   nothing.
2. **Language** (`lang_of`): last ≤12 words, recent words weigh most
   (decay 0.6). One language if ≥ 90 % sure; the two likeliest right after a
   switch; else the union of EN/DE/NL.
3. **Hypotheses** for the window [word−1, word+1]: dictionary candidates ≤ 2
   edits, Hunspell suggestions, split/merge/moved-space variants, combos.
   Top 24 by keystroke likelihood.
4. **Score** each hypothesis H = keystroke log P(typed | H)
   + LLM log P(H | up to 40 left words) + ln(0.02) per word unknown in the
   detected language. Normalise over all hypotheses incl. "as typed".
5. If no change passes the gate: **constrained LLM rewrite** (beam search over
   LLM tokens, constrained by a Levenshtein walk to stay close to the typed
   keys), new hypotheses scored the same way.
6. **Gate**: apply only if the target word's posterior ≥ 0.995 (0.9995 for a
   capitalised unknown word = maybe a name). Accent-only changes to common
   words are never applied. User capitals and apostrophe style are kept.

Known structural limit: a correct word that is never proposed (step 3/5) can
never be fixed — "randing"→"random", "maagroed"→"maar goed" fail this way.
Scores are over-confident: 99.5 % gate ≈ 97 % measured precision.

### Whole-line proposals (engine/src/llmfix.rs, `--line-fix`)

Per-word decisions miss typos that only the sentence reveals ("lite bit",
"Ar you"). A free LLM rewrite of the line finds them but changes 41–54 % of
lines, so the LLM only *proposes*:

1. In an idle moment after a finished word, the LLM rewrites the current
   sentence (≤ 12 words, greedy, "fix the typos" prompt). The line goes
   into the answer ("Typed: <line> / Fixed:"), and the typed line is
   drafted with the prompt, so an unchanged line takes one decode. A key
   stops the rewrite; a Return also aborts a running decode (llama.cpp
   abort callback), so Return never waits for it.
2. The word diff is split into one-word changes. Dropped before scoring:
   added/removed words, case/apostrophe/punctuation-only, moved spaces
   ("tot ype", the engine repairs those in one edit), not typo-sized,
   spelling variants (organise/organize).
3. Each change is checked like an engine decision, but in the whole line
   (after the neutral lead-in "Chat:\n"): keep, the rewrite's word, the
   engine's candidates. Same guards (code, quotes, names, "Mr. X").
4. Gates: unknown word fixed by the rewrite 0.7; real word 0.9 in English,
   0.999 in German/Dutch text; the engine's own pick of an unknown word
   0.999; the engine alone never changes a real word.

5. A fix of the newest word waits for the next word ("sam" may be the
   first half of "sam e"): it goes out once that word is a known word of
   three letters or more (also at Return), unless the newest word ends a
   sentence.

It runs with its own non-staged scorer (the staged one must not score
suffixes) and a rewriter context: two more LLM contexts. Windows Live passes
`--line-fix`; on the Mac, `trailtype --line-fix` starts the helper with
`--span --staged --return-ms 95 --line-fix` (`TT_PIPE_LINE_FIX=1 ./test.sh
--pipe` tests that path). Mac replay, chat dev set: 34 % → 71 % of typos
fixed, Return p95 63 ms; fresh English 77 % → 89 % with the same wrong
changes as without it. Evaluate with
`tt-span --modes full+llm-inc` (live order) or
`--protocol --staged --line-fix --pace 90 --return-ms 110` (the helper path).
Known limits: the word right before Return gets no line pass; a typo the
rewrite copies stays unless the engine is sure. On the Windows CPU a pass
takes ~170 ms (Mac GPU ~20 ms), so fast typing leaves less time for it:
chat dev set, typos fixed 12 % → 22 % at 90 ms per key, → 44 % at 200 ms
per key, Return wait unchanged (replay, 1268a94).

### Pipe protocol (span mode), one line each, tab-separated

App → brain: `R gen` new context · `P gen id token` finished token ·
`B gen` whitespace typed · `F gen` Return (decide the rest, no rewrite, answer
`D gen`) · `K gen id` backspace withdrew token id and everything after it ·
`O gen` backspace over whitespace, caret touches the last chunk again ·
`C gen text` read-only left context from the screen (after a click/app switch) ·
`U typed fixed` user undid this fix, never again · `Q` ping.
Brain → app: `S gen first_id last_id typed fixed posterior` · `D gen`.
With `--staged` (Windows only, off by default) an `S` can also come later,
after the `Q` that answered its `B`. See `docs/WINDOWS.md`.

## 3. The Mac

- macOS 27.2.1, Apple M5, Swift 6.4.2 (Command Line Tools only, no Xcode),
  Rust installed. Repo: `~/Development/trailtype`, private
  `github.com/cogwal/trailtype`. **Work on a feature branch off `main`** (do not push
  to `main`; Sander merges). `span-rewrite` was merged and deleted 2026-12-16.
- Data: `S="$HOME/Library/Application Support/Trailtype"` holds `model.ttlm`,
  `dicts/` (Hunspell en_US, de_DE_frami, nl_NL), `llm.gguf` (= Qwen3-1.7B Q8_0).
- Logs: `~/Library/Logs/Trailtype/trailtype.jsonl` (events, no text),
  `decisions.jsonl` (with `--trace`: typed/best/posterior per flagged word —
  contains text, local only).
- Accessibility permission is granted to the binary at
  `platform/macos/app/dist/trailtype` (and to the app that launches it).

### Commands

```bash
cd ~/Development/trailtype && git pull --ff-only
S="$HOME/Library/Application Support/Trailtype"

# build + unit tests (span_protocol needs the env vars)
(cd engine && cargo build --release --bins --features metal)
(cd engine && TT_DICTS="$S/dicts" TT_LLM="$S/llm.gguf" cargo test --release)

# offline eval (the main measurement), ~90 s
engine/target/release/tt-span --model "$S/model.ttlm" --dicts "$S/dicts" --llm "$S/llm.gguf" \
  --gpu 99 --modes full --tau 0.995 --examples \
  eval/fast-synth.tsv eval/fast-typing.tsv eval/live-2026-12-15.tsv
#   flags: --debug (top-4 hypotheses per flagged word) --left-words N --p-omit X
#          --lang-decay X --lang-oov-len N --no-short --no-lang --surprise X
#   env:   TT_N_CTX (LLM KV cache tokens, default 1024; raise with --left-words)

# model x context benchmark (writes bench/<stamp>/summary.tsv); run under caffeinate
caffeinate -i scripts/bench-models.sh --quick            # minutes
caffeinate -i scripts/bench-models.sh                    # all models, left 40/80/160: ~1-2 h
caffeinate -i scripts/bench-models.sh --long             # context test (see 6.1)
#   env: TT_MAX_PREFIX (LLM left-context cap in tokens, default 200; the script sets it)

# app
(cd platform/macos/app && ./build.sh)      # -> dist/trailtype + dist/trailtype-brain
platform/macos/app/dist/trailtype --span --trace   # live; Ctrl-C prints timing tables
# NEVER run `./build.sh install-agent` (it would start at login without --span).
```

Eval files (TSV: `typed<TAB>gold`): `fast-synth.tsv` (150 synthetic
fast-typing sentences, EN/DE/NL), `fast-typing.tsv` (Sander's real fast
messages + 5 code-switching lines), `live-2026-12-15.tsv` (his 3 live-test
texts today), `long-context.tsv` (built by `scripts/make_long_eval.py`: each
line of the three files with the 6 clean lines before it as context; the
context sentences are unrelated to each other, so it tests "does more text
hurt or help", not real discourse). tt-span prints `precision / recall / false per 1k / edits right
wrong false`, every edit with `--examples`, and a per-stage timing table.

## 4. Current numbers (span-rewrite, gate 0.995, M5)

| Build | P | R | false/1k | right/wrong/false |
|---|---|---|---|---|
| 1520fc1 (current), synth+fast+live | 96.8 % | 64.8 % | 0.83 | 215 / 5 / 2 |

Latency: flagged-word decision median ~170 ms, p95 ~490 ms; LLM scoring
~70 ms; one rewrite beam step ~20 ms; Hunspell ~30 ms. Return is held for the
last word: median ~36 ms, p95 ~290 ms (Sander finds Return a bit slow; cap
≈150 ms planned).

Live test 3 (b66136f, WhatsApp): fixed ar→are, f→if, cursr→cursor, no wrong
fixes; missed firs t (97.4 %), impossbl (96.9 %), "Ar you" at sentence start,
"to day", "lets if". Cursor visibly jumps in WhatsApp during a fix (200–380 ms).

Remaining wrong edits in the eval: "ia tl"→"ia to" (meant "at"), "nd"→"and"
(meant "And"), "Frieseur dasist"→"Friseur Das ist", "defederale straat"→"de
federale straat" (meant "staat"), "stayf rom begiinningto"; false: "lik" (in a
sentence that quotes the typo), "endtäuscht" (typo in the gold).

## 5. What was being tested when this was written

**Direct AX replacement instead of synthetic keys** (Sander chose: use it where
the app supports it, keep the 300 ms typing pause as fallback; the pause is
already in 1520fc1 for WhatsApp/Telegram).
- `AX.replaceDirect` (Keys.swift) + test command
  `dist/trailtype --ax-replace-test WORD FIXED` (7ae5b99): after 5 s, selects
  the last WORD before the caret in the focused field, sets the selected text,
  restores the caret, prints each step.
- Result so far: **TextEdit 3/3 ok, 3–5 ms** (chat apps: only with Sander present). Not yet tested: WhatsApp,
  Telegram, Claude app (Electron), Zen browser (Gecko — the earlier spike found
  AX *writes* damage text in Gecko, so expect a no there).
- To finish: in each app, type `hello wrold how are you` in an **unsent draft**
  (WhatsApp/Telegram: the chat with yourself / Saved Messages; Zen: a new tab
  with `data:text/html,<textarea>`), run the test command, check the text
  and caret, clear the draft. 3 runs per app. Also check **Cmd-Z** after a
  direct replace (undo must not eat the user's own typing).
- Then wire it in: per-app result table in code (bundle-id → `direct` /
  `keys` / `keys+pause`), `applyOne` uses `replaceDirect` for `direct` apps and
  falls back to keys if it returns nil.

## 6. Work queue for tonight (in order)

1. **Model and context benchmark** (Sander asked for this explicitly).
   First dry run (2026-12-15 23:08, `--quick`, fast-typing + live only):
   Qwen3-1.7B P 88.9 % R 51.8 % decide median 281 ms; Qwen3-0.6B P 84.6 %
   R 48.2 % 191 ms; left 40 vs 160 identical, because those lines are short —
   use `--long` for the context question (left context is capped by
   TT_MAX_PREFIX tokens, which the script raises with --left).
   `scripts/bench-models.sh` downloads and runs Qwen3 0.6B/1.7B/4B, Gemma 3
   1B/4B, Llama 3.2 3B, SmolLM3 3B, Phi-4-mini at left context 40/80/160
   words. Report a table: precision, recall, false/1k, decide median/p95,
   RAM. Also try **base (non-instruct) models** where a GGUF exists (scoring
   raw text may suit base models better), e.g. a Qwen3 base. Pick by: precision
   first, then recall, then p95 latency (must stay < ~500 ms on the M5).
   The app's seed read-back is 400 chars (`seedFromScreen` in Engine.swift);
   if a bigger context wins, raise that too and pass `--left-words` from the
   app to the brain (main.swift builds the brain args).
2. **Finish the direct-replace test** (section 5) and wire it in.
3. **Recall: get the right word proposed.** "random" for "randing",
   "maar goed" for "maagroed" never appear. Ideas: a free (unconstrained) LLM
   rewrite of the flagged clause, then keep only word changes the keystroke
   model finds plausible; or more Hunspell suggestions / 3-edit candidates for
   long words. Sander's open card: "add a free LLM rewrite". Measure on the
   eval before any live test.
4. **Calibration**: the 0.995 gate gives ~97 % precision. Fit a calibration
   (e.g. temperature on the LLM term, or per-feature weights) on fast-synth and
   check on fast-typing/live, so the gate means what it says.
5. **Return hold** cap ~150 ms (decide the last word after Return instead).
6. More real eval data: Sander's code-switching sentences (ask him; only 5 now).

## 7. Working rules (Sander's preferences)

- **Show the work.** For every step: the exact command, where it ran, the raw
  output (result rows, edits), and the commit link. No hidden work, no
  summaries without data.
- **No cloud testing.** Build and evaluate on the Mac only.
- **Architecture choices are Sander's.** Propose options with trade-offs; don't
  switch approach silently. Code as complete files, concise and direct.
- **Pre-tested only.** Don't hand him something to try live before the eval
  shows it works.
- Commit to your feature branch with clear messages; keep each experiment behind a
  flag until it wins; put benchmark outputs under `bench/` and commit the
  `summary.tsv` files.

## 8. Safety rules for an unattended agent

- **Tonight: do not touch WhatsApp, Telegram or any chat app at all.** The
  direct-replace test there waits until Sander is present. Unattended, use
  only TextEdit and a local `data:text/html,<textarea>` page in Zen.
- **Never send a message** in any chat; never press Return in a chat field.
- Keep the Mac awake: run long jobs under `caffeinate -i`.
- **Never run the live app unattended** (`dist/trailtype` edits text in
  whatever app is in front). Live typing tests need Sander.
- Never type or read private content; the `--ax-replace-test` command prints
  up to 200 characters of the focused field: only run it in a test field.
- Never install the login agent, change system settings, or touch other repos.
- Don't delete user data in `~/Library/Application Support/Trailtype`; put new
  models in `~/models`.
- Keep Python and Rust in lock-step only for the core golden test
  (`core/` model + channel); the span corrector is Rust-only.

## 9. Decision history (short)

D1 apply via synthetic keys + AX read-check (spike, all 6 apps) · D2 Rust core,
Swift shell · D3 small pretrained LLM as scorer · D4 keep the pipeline,
Hunspell dictionaries, LLM in a separate helper · D5 LLM proposes fixes: cheap
flags → dictionary suggestions + LLM score, constrained LLM rewrite only when
the gate isn't passed · language-aware dictionaries (Sander) · 2026-12-15
night: direct AX replace where supported, typing pause as fallback ·
2026-12-17: whole-line proposals (LLM proposes, engine checks; a free rewrite
changed 41–54 % of lines) · English first (Sander).
