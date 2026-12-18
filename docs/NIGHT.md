# Trailtype overnight results · 16 December 2026

**Keep the local Swift and Rust design. Hold the release.** The faster path cut median decision time by 54% on the original mixed benchmark. Incorrect or unwanted edits fell from seven to three. The speed target passed. Precision and false edits per thousand still miss the shipping thresholds. No live session was started.

## What improved

Apple M5, Metal, installed Qwen3 1.7B Q8, 40 left words, gate 0.995. The first pair below repeats the handoff's historical simulation. The second pair replays the actual helper protocol on the fast-typing and live-test fixtures. The fifth row runs the full mixed set through that protocol. Baselines use the handoff engine at `cf476c6` with the replay instrument added. Each timing is one run without another benchmark competing for the GPU.

| Test | Correct / wrong / false | Precision | Recall | False per 1,000 | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed simulation before | 215 / 5 / 2 | 96.8% | 64.8% | 0.83 | 169.6 ms | 506.8 ms |
| **Mixed simulation after** | **212 / 2 / 1** | **98.6%** | **64.1%** | **0.42** | **77.8 ms** | **292.5 ms** |
| Fast + live replay before | 24 / 2 / 1 | 88.9% | 51.8% | 2.36 | 191.3 ms | 409.6 ms |
| **Fast + live replay after** | **24 / 0 / 0** | **100%** | **51.8%** | **0** | **67.2 ms** | **185.5 ms** |
| Mixed protocol after | 211 / 2 / 1 | 98.6% | 63.8% | 0.42 | 73.6 ms | 278.4 ms |

Times measure a flagged decision after lookahead. They exclude the time spent typing the next word, field rendering and caret motion. End-to-end simulation time on the mixed set fell from 82.5 to 42.7 seconds. The new build fully restored 55 of 144 erroneous lines, down from 56. A wrong automatic change costs more than a missed fix, so this trade-off is intentional.

A correct edit is a matching word-level diff. A wrong edit changes a region with an error but misses the exact target. A false edit touches a region labeled clean. Adjacent repairs may count as one diff. Recall counts underlying error units. The short replay issued 26 fixes, counted as 24 correct diffs, and restored 9 of 22 erroneous lines. This small, repeatedly inspected set cannot prove 99.5% precision. Even 24 independent perfect edits would give a one-sided 95% lower bound of only 88.3% using `0.05^(1/24)`.

### Remaining mistakes

The mixed set has one partial repair of `defederale straat` to `de federale straat` where the final word should be `staat`. It also changes `stayf rom begiinningto` to `stay from beginning` where the gold retains `begiinning` and a final `to`. The false change is `endtäuscht → enttäuscht`, an apparent source typo. All three still count against the score.

| Additional protocol test | Outcome | Flagged p95 |
| --- | --- | ---: |
| 96 clean stress lines | No changes in 1,025 words | 211 ms |
| 60 typo stress lines | 43 restored, one wrong variant, 97.7% precision, 73.1% recall | 231 ms |
| 450 single slips, 150 per language | 355 restored, four wrong, one clean change, 98.6% precision, 78.9% recall | 287 ms |
| 30,047 unmodified UD words | 14 interventions, 0.47 per 1,000 | 385 ms |

The typo variant was `no chmal → nochmal` against `noch mal`. The larger diagnostic still has a brand-like fragment changed to a common word and a Dutch article substituted for a pronoun. The unmodified corpus includes existing mistakes such as `recieve`. Count all interventions conservatively until reviewed. The stress sets are disjoint from the original fixtures but were inspected during development. A new locked test is required before shipping.

## Choosing the model

The full [27-run comparison](../bench/night/mixed/summary.tsv) used the same 401 error units and 2,403 clean units in each run, with six preceding gold lines supplied read-only. Those lines are unrelated, so this measures sensitivity to extra context. It does not show how a long conversation would affect decisions. The screen used the intermediate three-step limit for isolated words. The final length-based cap recovered two Dutch words on the single-slip check.

At each model's best precision, then recall, among settings below 500 ms p95, the results were as follows. Ties use unrounded counts. Peak RSS includes the helper, model and dictionaries.

| Model | Left words | Precision | Recall | False per 1,000 | Median | p95 | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-1.7b | 40 | 98.6% | 64.1% | 0.42 | 90.3 ms | 290.2 ms | 2257 |
| qwen3-0.6b | 40 | 98.6% | 61.8% | 0.42 | 45.0 ms | 190.3 ms | 1186 |
| gemma3-1b | 40 | 96.8% | 63.6% | 0.83 | 63.8 ms | 204.3 ms | 1565 |
| qwen3-base-1.7b | 80 | 98.6% | 64.6% | 0.42 | 119.1 ms | 321.6 ms | 2327 |
| smollm3-3b | 40 | 98.6% | 64.8% | 0.00 | 150.7 ms | 423.9 ms | 2324 |
| gemma3-4b | 80 | 97.4% | 69.1% | 1.25 | 201.8 ms | 491.7 ms | 3039 |
| llama3.2-3b | 40 | 97.7% | 63.6% | 1.25 | 148.7 ms | 463.7 ms | 2433 |
| qwen3-4b | 160 | 97.3% | 66.1% | 1.25 | 193.9 ms | 480.0 ms | 3045 |
| phi4-mini | 160 | 98.7% | 66.3% | 0.42 | 177.3 ms | 434.3 ms | 3042 |

**Keep Qwen3 1.7B Q8 and 40 words.** Phi-4 Mini led the seeded replay by a tenth of a precision point. In fresh, unseeded replay with the final beam, Phi and SmolLM each restored 21 correct diffs from the short set against Qwen's 24. Phi's p95 was 345 ms versus 186 ms. On the 450-slip sample, Phi produced four false edits and SmolLM two against Qwen's one. Qwen3 Base repeated the wrong `ia tl → is to` change. The small Qwen was fast, but on the earlier short replay it also gave up three correct edits. Longer context offered no consistent benefit. The app keeps the existing 400-character seed. The installed model is untouched. The seven additional local candidates occupy about 13 GiB in `~/models`.

## What changed for a typist

- The helper checks a completed word once it has one word to its right. If the next word is already in progress, Swift can now apply a verified fix without waiting for another space. It checks the whole suffix through the caret. An unavailable read defers this early edit. A mismatched read blocks it. A pending dead key also blocks movement.
- A fix and its undo keep identical leading characters in place. This saves two key presses per retained character without increasing the number of arrows. The app still verifies and tracks the full span. In the 215 grouped changes in the first optimized mixed run this would cut deletions plus retyped characters from 3,057 to 1,917. That estimate excludes navigation and app rendering time.
- Double Right Option teaches a veto and now rebuilds the helper's context from the restored text. Later proposals for the superseded spelling are discarded. A failed key edit read-back also clears stale history.
- Return has a 150 ms target from key-down, with 110 ms for queued helper work and 40 ms reserved for the edit and replay. A late answer cannot be applied to an identical next line. Empty replies do not incur an edit delay. A click or app switch during the hold cancels the stale Return. A key sequence already underway, macOS scheduling or a slow field can still overrun the budget.
- The model sees English, German and Dutch context. The app resets on navigation and focus changes. Two common words from another language can override a misleading earlier seed. Locking a language would break real switches. Increasing the language decay from 0.6 to 0.9 lost one correct edit on the short replay.

## Where the time went

Rust shares token histories across candidates and omits unused final logits. The eight-candidate numerical check reduced 20 suffix tokens to six decoded tokens. It compares with serial scoring and repeats after changing the prefix. Shortening a cached prefix now recomputes its boundary logits. The original and up to 24 suggestions fit in one batch. If a batch fails, the engine abstains. Hunspell runs only when its output can enter the shortlist.

The focused beam spends most of its effort on the uncertain word. Interacting errors still get the wider search. Stem completions add candidates that the ordinary beam prunes. A missing space plus swapped letters can now yield two words. Explicit literals, spelling mentions, names, plausible compounds and punctuation have extra protection. The examples below use the original fixtures.

- `tot ype → to type`, `gof or → go for` and `maagroed → maar goed` pass.
- `randing → random` is now proposed. In the example, `branding` competes strongly enough to make abstention safer. An unrestricted rewrite remains outside the automatic edit path.
- The earlier `ia tl → ia to`, `nd → and` and the change to quoted `lik` no longer fire. Two of these remain unfixed.

### Calibration and trade-offs

The threshold measures confidence within the proposed alternatives. Actual user agreement still needs independent calibration. The synthetic tuning split gave the following fresh protocol runs at the same 0.995 gate.

| LLM weight | Precision | Recall | False per 1,000 |
| ---: | ---: | ---: | ---: |
| 0.75 | 98.2% | 59.7% | 0.51 |
| 0.90 | 98.4% | 64.3% | 0.51 |
| **1.00** | **98.4%** | **65.8%** | **0.51** |
| 1.10 | 97.9% | 66.1% | 1.01 |
| 1.25 | 97.4% | 66.4% | 1.01 |

Keep weight 1.00 and both thresholds, 0.995 normally and 0.9995 for unknown capitalized words. A frozen sweep reached 100% on just 99 synthetic edits at 0.99999, while recall fell to 34.5%. Filtering earlier edits also changes future context, so this is a sensitivity check only. Skipping n-gram scans at Return reduced synthetic helper p95 from 151 to 74 ms but introduced a wrong German edit. Restricting the remaining scans by language added another wrong edit. Both experiments were removed.

## Safety and verification

The release build runs a Swift event tap with a separate Rust helper under a network-denied sandbox. The client refuses to launch without the sandbox. Secure input and excluded apps reset context before ordinary text handling. Decision text is collected only with explicit local tracing. Leave `--trace` off. Learned undo pairs are stored locally. No live tap, agent installation, chat application or private draft was used for these tests.

The isolated TextEdit probe could not acquire the focused AX element or caret in this launch context. A normal selection, replacement and Undo in the scratch document succeeded. Native AX replacement still needs a successful probe. The earlier handoff's TextEdit result remains unconfirmed here. Direct writes stay opt-in with `--direct-textedit` in TextEdit only. A partial write cannot trigger a second synthetic edit. Slow apps retain the 300 ms pause. The legacy fallback can still edit blind in a field that hides its text at a normal boundary. Programmatic focus changes within one app can evade detection. Cursor movement, native Undo and perceived latency in actual applications still need attended tests.

### Offline checks

| Check | Result |
| --- | --- |
| Rust engine, including optional model tests | 14 library and 6 replay tests passed with Metal. The prefix and shared-history checks compare batched and serial suffix scores on both CPU and Apple GPU. |
| Swift queue and field tests | 29 passed on each of ten runs. Empty flush median 0.06 ms. An unresponsive helper replayed Return in 113–120 ms in the fake field. |
| Swift → sandboxed helper → in-memory field | Three paced corrections, protected filename and identifier, four rapid bursts with four following clean lines. No late changes to the next line. The longest Return in the last run was 92 ms. No macOS events posted. |
| Rust helper subprocess | The real pipe passed stable token IDs, undo veto, reset, read-only seed, withdrawal, reopen, late generation, flush, ping and owner-only JSONL checks. |
| Core and prototype | Three core tests, two 450-case golden checks with and without dictionaries, C ABI smoke test, 14 Python tests. |
| Build checks | Engine formatting and Clippy passed. Both macOS release executables passed strict signature verification. |

Three of 24 Return flushes took at least 110 ms in the budget replay. None contained a fix. The replay excludes already queued work and app overhead. The Swift timing tests exercise the queue, but their field is a test double.

A new Metal regression test exposed a shutdown assertion after all tests had reported success. Models used to be deliberately leaked and the binaries bypassed destructors. The caller now owns the weights until the last context drops. Both CPU and Metal scores are checked, and normal teardown works. This changes an internal Rust construction API to `LlamaWeights::load(...)` followed by `weights.scorer(...)`. The helper protocol is unchanged. The final rebuilt engine reproduced every edit on the short replay, mixed replay and historical simulation. The repeated mixed simulation measured 77.7 ms median and 291.7 ms p95.

Cargo's core release profile uses abort-on-panic. A repeat test build hit an artifact collision with the unwinding test harness. The final core test command used `CARGO_PROFILE_RELEASE_PANIC=unwind` for tests only. The production library and C smoke check kept the normal profile. The missing dictionary golden fixture was generated locally under `bench/night`.

### Reproduction and evidence

- [Offline evaluation commands](../eval/README.md) and [macOS checks](../platform/macos/app/README.md). Run `./build.sh` then `./test.sh --pipe` from the app directory. Neither starts the live application.
- [Trial results](../bench/night/summary.tsv) use milliseconds. Compare `isolated-old-*` with `final-*`. The `signed-*` rows are repeats using the rebuilt evaluator after the lifetime fix. The signed helper is tested separately. The early `baseline` and first model screen overlapped other work, so use the isolated timings for comparison.
- [Original quick screen](../bench/night/models/summary.tsv), [seeded quick screen](../bench/night/seeded/summary.tsv), [full seeded screen](../bench/night/mixed/summary.tsv) and [model checksums](../bench/night/checksums.sha256). Model screen times are in microseconds. The full seeded screen used the three-step isolated beam from the `c7cb2ac` experiment with `TT_ADAPTIVE_BEAM=1`. The final depth rule is in `aef31d5`.
- On the test Mac, `bench/night/commands.log` and `bench/night-{swift,latency,eval}/commands.log` contain the commands, directories and output. Redirected output stays beside them, including `final-*.txt`, `verify.log`, `final-engine.log`, `final-pipeline.log`, `final-helper.log` and the model subdirectories. These files can contain local examples. Only summaries and checksums from these benchmark directories are tracked. The local commit index is in `bench/night/commits.md`.

## Next backlog

| Priority | Next deliverable | Acceptance criterion |
| --- | --- | --- |
| P0 | A separate, consented EN/DE/NL typing set with switching, quoted text and names | Evaluate locked settings on untouched data. Require ≥99.5% precision, ≤0.1 false edits per 1,000 clean words and flagged p95 below 500 ms. Include per-language counts and uncertainty. |
| P0 | Verify native field operations with the user present | Three isolated trials per supported app, matching final text, exact caret and one-step native Undo. Fail closed on partial writes. No message sends. Keep Gecko writes disabled. |
| P0 | Measure the entire hold from physical key-down to visible replay | Inspect p95 and maximum in each app. Include slow AX, repeated Return, same-app field changes and focus changes while typing. |
| P1 | Improve recall on ambiguous short fragments | Try additional right context only on uncertain cases. Measure any extra delay and reject regressions on clean and switched text. |
| P1 | Review gold labels independently | Preserve all original scores. Add an adjudicated view for existing source typos, acceptable variants and partial repairs. |
| P2 | Experimental free proposals | Only offline. Compare their added correct edits with the extra false edits and compute cost before exposing any flag to users. |
