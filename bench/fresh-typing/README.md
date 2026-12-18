# Fresh typing · 16 December 2026

168 original synthetic drafts modeled on fast conversational typing. The
[fixtures](../../eval/fresh-typing) were committed at `25de983` before either
engine saw them. They include dropped endings, misplaced spaces, omitted
apostrophes, adjacent slips and language switches. They contain many simple
letter swaps. Do not extrapolate these rates to the user's real writing.

## Same drafts, same model

| Helper | Median | p95 | Precision | Recall | Wrong edits | Fully restored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Handoff `cf476c6` with replay instrumentation | 124.0 ms | 387.6 ms | 95.3% | 69.5% | 14 | 74/168 |
| Merged `e81122f` | 66.4 ms | 186.3 ms | 97.3% | 69.9% | 8 | 77/168 |

Median decision time fell 46.5% and p95 fell 51.9%. Of the 429 error units,
the merged helper repaired 300. Those repairs form 285 correct edits after
grouping. Both helpers left all 2,929 words in the clean copies alone.
Apostrophe style alone accounts for four wrong edits in the older build
and one in the merged build. The merged helper meets the
500 ms decision target and falls short of 99.5% precision.

A repeat of the combined run without the threshold sweep reproduced all
headline counts (66.8 ms median, 182.2 ms p95). One incorrect German output
started with a lowercase letter on repeat. The separate group runs below
had one extra correct edit (`msitaks → mistakes` in the burst set). Use
the combined run for totals. The cause of this variation is unresolved.

## What broke

The merged build made eight wrong edits. Four involve word boundaries. One
differs from the target only in apostrophe style. Exact scoring counts all eight.

| Typed | Produced | Intended |
| --- | --- | --- |
| gof ora | go fora | go for a |
| sotp s | stop s | stops |
| meeritjd | meerijd | meer tijd |
| get s almsot | get s almost | gets almost |
| cnat | cant | can’t |
| dindt | didn't | didn’t |
| runterldaen? | Herunterladen? | runterladen? |
| stesd | steed | steeds |

Prioritize checking the word on both sides of a proposed space change.
A higher global threshold alone looks unpromising. Filtering the same
proposals at 0.9995 left three mistakes and cut recall to 58.0%. None of
the six thresholds tested on the frozen proposals reached 99.5% precision.
A fresh replay is needed to evaluate any actual threshold change.

## Merged build by draft type

| Group | Precision | Recall | Fully restored | Decision p95 |
| --- | ---: | ---: | ---: | ---: |
| English | 96.9% | 76.5% | 45/80 | 171 ms |
| Dutch | 96.6% | 59.6% | 11/24 | 206 ms |
| German | 96.6% | 57.7% | 8/24 | 170 ms |
| Language switches | 100% | 61.1% | 6/16 | 342 ms |
| Longer bursts across languages | 97.6% | 73.4% | 7/24 | 177 ms |

On a separate replay with a 110 ms limit on helper Return processing,
10 flushes timed out and 9 fixes were dropped. Recall was 68.3% with 73
drafts fully restored. This estimates a helper deadline and excludes
typing, queueing, field updates and cursor movement.

## Method

The [runner](../../scripts/bench_fresh.sh) uses the offline protocol with a
fresh context per draft, Qwen3 1.7B Q8 on Metal, full mode, 40 left words,
Hunspell n-grams enabled and gate 0.995. Each timing is one run. Decision
times start after lookahead on flagged text. Precision counts grouped edits.
Recall counts error units. Whole drafts must match after whitespace splitting.
The controls replay every intended draft with no introduced errors. Even
zero changes in 2,929 words would give a one-sided 95% upper bound of about
1.02 changes per 1,000 under an independent Poisson model, above the 0.1 target.

See the [full results](summary.tsv) and [replay instructions](../../eval/README.md#fresh-conversational-benchmark).
