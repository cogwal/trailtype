# Trailtype plan

Status: concept → prototype. Last updated 2026-12-14.

## 1. What we are building

An invisible typing assistant for macOS and Windows. Keystrokes are noisy
evidence, context and the user's history are the expectation, and one decoder
outputs the most likely intended text. Fixes are applied silently, 2–3 words
behind the cursor, only at high confidence. Everything runs locally.

The six rules from the brief are treated as hard requirements and are encoded
as tests (`proto/tests/test_decoder.py`) so a regression fails CI.

## 2. System overview

```
 ┌──────────── platform shell (per OS) ─────────────┐      ┌────────── core (shared) ───────────┐
 │ key capture  →  token stream (chars + timing) ───┼─────▶│ segmenter → decoder → policy       │
 │ text access  ◀─ apply fix / undo  ◀──────────────┼──────│   channel model  (keyboard, timing,│
 │ app context (bundle id, secure input, field type)│      │                   personal slips)   │
 │ undo hotkey                                      │      │   language model (n-gram + small   │
 └──────────────────────────────────────────────────┘      │                   local transformer)│
                                                           │   personal store (encrypted, local) │
                                                           └─────────────────────────────────────┘
```

* **Core** (one codebase, both OSes): segmentation, decoder, confidence policy,
  learning from undos and self-corrections, personal lexicon, shorthand.
  Exposed through a small C ABI. No OS calls, no network code at all.
* **Platform shell** (per OS): captures keys, reads/writes text in the focused
  app, knows which app/field it is in, owns the undo hotkey and permissions.
* **Policy** is separate from the decoder: the decoder says "I think X with
  p=0.993", the policy decides whether that is allowed here (rule table, app
  deny-list, secure fields, the word under the cursor, lag).

## 3. Decisions for Sander

### D1. How we read and change text in other apps (the biggest risk)

| | A. Input method (IMK on macOS, TSF text service on Windows) | B. Event tap/hook + Accessibility (AX on macOS, UI Automation on Windows) | C. Event tap/hook + synthetic keystrokes (select back, retype) |
|---|---|---|---|
| How a fix is applied | `insertText:replacementRange:` / `ITfRange::SetText` – the official way to edit text | Set selected range + selected text via AX/UIA, restore caret | Move caret back, select, type replacement, move caret forward |
| Coverage | Native Cocoa / modern TSF apps good. Chromium/Electron, terminals, Java: partial, varies by version | Native apps good. Web/Electron need extra AX enabling, inconsistent; Google Docs (canvas) poor; terminals none | Almost everywhere |
| Rule 6 (no visual noise) | Clean | Clean when it works | Caret visibly jumps; risky |
| Racing the user | Edits are serialized by the OS | Small race window; buffer keys during apply | Must swallow keystrokes during apply (10–30 ms) |
| App undo stack | Usually one entry, sane | Varies | Several entries, messy |
| Setup | User switches to a "Trailtype" input source per layout; we must replicate dead keys/Option-combos (umlauts) | Accessibility + Input Monitoring permission on macOS; none special on Windows | Same as B |
| Password fields | Excluded by the OS | Must check secure-input / field role | Must check |

**Decided (2026-12-15, after the spike): synthetic keys apply every fix; AX
is used read-only to confirm the target text where the app exposes it.**
Terminals (Ghostty) stay off by default because edits there are blind.
Results: [SPIKE-MACOS.md](SPIKE-MACOS.md). Original reasoning below.

Don't pick on paper. Run a 1-week macOS spike that
implements the *apply* step for A and B (C as a baseline), then measure a
capability matrix on the apps you actually type in. Likely outcome: B as the
default path with per-app capability probing, A where B fails, C only for an
explicit allow-list. Decide after the matrix.

### D2. Language for the core

| | Rust | C++ |
|---|---|---|
| Safety in a process that sees every keystroke | Memory-safe by default | Needs discipline, sanitizers, fuzzing |
| Platform glue | `objc2` / `windows-rs` are good; Swift shell via C ABI also fine | Native everywhere |
| ML / LM libs | `llama.cpp` and KenLM via bindings | Native |
| Your fluency | You have Rust installed; C++ is your strongest | Fastest for you |

**Decided (2026-12-15): Rust core.** Rust core with a C ABI; Swift shell on macOS (AX/IMK
APIs are least painful there), Rust or C++ shell on Windows. If you'd rather
move faster in C++, the architecture doesn't change.

### D3. Language model

| | n-gram (KenLM-style, pruned) | small local transformer (≈0.5–1B, quantized, llama.cpp) |
|---|---|---|
| Latency | < 1 ms | ~20–100 ms per sentence on Apple Silicon (fine at pauses) |
| Size | 100–400 MB for EN+DE+NL | 300–700 MB |
| Good for | word-level non-word fixes (needs to be instant) | sentence-level real-word errors, code-switching |

**Recommendation:** both. n-gram for word-level, transformer only at pauses /
sentence end (rule 3). The prototype shows real-word fixes with bigrams are not
safe (82% precision), so that pass stays off until the transformer is in.

### Input context (from Sander)

macOS layout is **US International**; umlauts are typed with the dead key
`"` + letter. Consequences: the channel model must know dead-key slips (`"a`
meant as quote + a becomes `ä`; a skipped dead key gives `a` for `ä`), the
input-method path must reproduce US-International dead keys, and the keyboard
geometry is the US one.

## 4. Push-back and open risks

1. **Shorthand without decisions.** "Learned shorthand expanded silently"
   means guessing that `mtg` should become `meeting`. If it's learned purely by
   observation, the first expansions are guesses → violates rule 4. Proposal:
   learn only from evidence you already gave (you typed `mtg`, then deleted it
   and typed `meeting`, ≥3 times), plus an optional plain-text file you can
   edit. No UI either way.
2. **Text changing behind the cursor while you read it** may itself feel like
   noise. We measure this in shadow mode before going live.
3. **Code editors and terminals** are where silent fixes do damage. Default
   deny-list: terminals, IDE editors, password managers, anything with secure
   input. Opt-in per app.
4. **German/Dutch compounds and inflections** are the biggest false-fix source
   in the prototype (e.g. `treuhänderische` → `treuhänderisch`). Partly fixed
   (inflection guard, compound prior); needs your own text as lexicon.
5. **Undo hotkey** must be global, one key, and not collide with anything.
   Candidates: double-tap Right ⌥ / Right Alt, or a dedicated F-key. Your call
   once the shell exists.
6. **App Store / notarization:** an event tap + accessibility app can be
   notarized and distributed outside the App Store; App Store is not realistic.
   Fine for personal use.

## 5. Privacy design (hard requirement)

* No networking code in the core. On macOS the core runs as a sandboxed XPC
  helper *without* the network entitlement, so the OS enforces "no traffic";
  the shell can't be sandboxed (Accessibility/event taps require that), so it
  holds no text state and links no network code. On Windows, a firewall rule
  blocks both binaries. CI checks that no network symbols are linked.
* Personal data (lexicon, slip statistics, keystroke logs) encrypted at rest,
  key in Keychain / DPAPI.
* Secure input fields (passwords) are never read or logged.
* Model files come through a separate **model fetcher**, the only component
  that can use the network:
  * a small signed helper (`trailtype-models`), separate from the core and
    the shell, run on first launch and on demand (menu item / CLI);
  * it only *downloads*: fixed HTTPS URLs from a manifest built into the app
    (GitHub Releases of this repo), no request body, no identifiers, no
    telemetry; every file is checked against the manifest's SHA-256 before use;
  * it never sees typed text or personal data (separate process, no access to
    the personal store); the core stays without network entitlement and only
    reads verified files from the models folder;
  * resumable, shows size up front (EN+DE+NL n-gram ≈ 300 MB, transformer
    ≈ 0.5 GB optional), and works offline from a file you copy in.
  This is a one-time setup step, not visual noise while typing (rule 6).

## 6. Phases

| Phase | Goal | Exit criterion | Your time |
|---|---|---|---|
| **0. Decoder prototype** ✅ | Noisy-channel decoder (Python), EN/DE/NL, eval harness | Runs; tests encode the rules; numbers below | Review this doc (15 min) |
| **1. Your data** | Local keystroke logger on your Mac (chars, timing, backspaces; skips secure input; encrypted). Your own backspace-corrections become labeled typos | 2 weeks of normal typing | Grant Input Monitoring once; forget it |
| **2. macOS integration spike** | Apply-a-fix via A/B/C; capability matrix on your top apps | Matrix filled, D1 decided | 30 min: list apps, try the matrix tool |
| **3. Native core** ✅ | Port decoder to Rust (or C++), C ABI, < 1 ms/word, golden tests vs Python | Matches Python output on eval set | none |
| **4. Shadow mode** | Runs live, applies nothing, scores itself against your own corrections | Precision ≥ 99.5%, ≤ 0.1 false fixes/1k words on *your* typing | none (automatic) |
| **5. Live word-level (macOS)** | Fixes on, undo hotkey, undo learning, deny-list | 1 week of use, you'd keep it on | Daily use + a short weekly note |
| **6. Sentence level + shorthand** | Local transformer at pauses; shorthand from your corrections | Same bar as phase 4 for real-word fixes | Weekly note |
| **7. Windows** | Port shell (hook + UIA / TSF), reuse core | Same bar, on your Windows box | Install + use |

## 7. Development environment

* **macOS:** Xcode (Swift shell), Rust stable (`rustup`), Python 3.12 + `uv`
  or `venv` for `proto/`, `cargo-nextest`, Instruments for latency.
* **Windows:** Visual Studio 2022 Build Tools, Rust MSVC toolchain, Python.
* **CI (GitHub Actions):** macOS + Windows runners build core and run tests;
  the eval harness runs on every PR and fails if precision drops or false
  fixes per 1k words rise versus `main`.
* **Data:** open corpora fetched by `scripts/fetch_data.sh` (never committed);
  personal data never leaves your machines and is never in the repo.

## 8. Repository layout

```
trailtype/
  proto/              Python reference decoder + evaluation harness (now)
  core/               Rust (or C++) decoder, C ABI            (phase 3)
  platform/macos/     Swift shell: capture, AX / IMK, hotkey   (phase 2)
  platform/windows/   hook + UIA / TSF                         (phase 7)
  tools/logger/       local keystroke logger                   (phase 1)
  scripts/            data fetch, model build
  docs/               PLAN.md, EVAL.md, decisions (ADRs)
```
