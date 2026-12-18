# Prototype evaluation (phase 0)

Command (reproducible):

```
scripts/fetch_data.sh
cd proto && python -m trailtype.evaluate --sentences 600 --seed 11
```

Setup: held-out Universal Dependencies test sentences (EN: EWT+GUM, DE: GSD,
NL: Alpino+LassySmall) plus a stream that switches language every sentence.
8% of words (length ≥ 3) get one synthetic slip (neighbour-key substitution,
omission, insertion, transposition, dropped umlaut). The decoder streams left
to right and never sees words not typed yet. Defaults: lag 1, τ = 0.99,
real-word pass off.

## Results (35,846 words, 2,306 injected typos)

| | precision (raw) | recall | false fixes / 1k clean words | ms / word (Python) |
|---|---|---|---|---|
| EN | 96.0% | 57.8% | 1.15 | 0.28 |
| DE | 92.1% | 52.8% | 2.38 | 0.36 |
| NL | 97.1% | 51.0% | 0.33 | 0.25 |
| mixed | 94.9% | 55.0% | 1.16 | 0.32 |
| **all** | **94.9%** | **54.0%** | **1.22** | 0.30 |

"Raw" counts every change to a word that was clean in the corpus as a false
fix. I reviewed all 41 of those by hand: **26 were real typos in the source
text** that the decoder fixed correctly (`thier→their`, `jezt→jetzt`,
`angenhem→angenehm`, `Ayslbewerber→Asylbewerber`, …). Counting those as
correct:

* **precision ≈ 96.9%**, **false fixes ≈ 0.45 per 1,000 clean words**.

Target for going live (phase 4, on your own typing): ≥ 99.5% precision and
≤ 0.1 false fixes per 1k words. We are ~5× off on false fixes.

## What goes wrong (all remaining errors)

| Kind | Examples | Planned fix |
|---|---|---|
| German/Dutch compounds | `Bundesarbeitsministerium→…ministerin`, `Zehnjahresvertrag→Einjahresvertrag`, `broedcellen→bloedcellen` | better compound model; your lexicon; never edit inside a compound's head at word level |
| Names / acronyms | `Cornyn's→Corbyn's`, typed `Cxdu` (for CDU) → `Cdu` | personal lexicon from your history; skip all-caps intent |
| Cross-language pull | Dutch `problematiseren→` German `problematisieren` | per-sentence language posterior is too soft; use your language mix |
| Wrong target for a real typo | `maks→make` (meant *mask*), `vielr→viele` (meant *vieler*) | right context needs a better LM; timing evidence |
| Inflection (partly fixed) | `ungepflegtes→ungepflegten` | inflection guard (added), sentence-level grammar later |

## Caveats

* Synthetic slips are cleaner than real ones. Phase 1 replaces them with your
  own typos, labeled by your own backspace corrections.
* No timing evidence yet: the channel model has the hooks, the data doesn't.
* LM is a small bigram model (UD treebanks) + `wordfreq` unigrams.
* Real-word pass with bigrams: 9 right / 2 wrong (82%) → disabled.
