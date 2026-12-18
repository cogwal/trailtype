# D4: architecture review (2026-12-15, after live rounds 1–2)

Question from Sander: is "noisy-channel candidates + scorer + confidence gate"
still the way to go, now that real typing showed poor recall?

## What the evidence says

Eval: 5,848 words EN/DE/NL, synthetic slips (8%), tau 0.99, lag 1.

| | precision | recall | false fixes / 1k |
|---|---|---|---|
| Word-pair model (app today) | 93.6% | 55.8% | 1.82 |
| + Qwen3-0.6B scorer | 97.2% | 67.0% | 0.91 |
| + Gemma 3 1B scorer | 93.4% | 69.5% | 1.82 |

Many "false fixes" are typos in the test text itself (angenhem, fazinierend).
Gemma 1B is not better than Qwen 0.6B: bigger is not automatically better.

Where the misses come from (live + offline):

1. **App, not decoder** (fixed in f013c23/2e2e050): dead keys dropped umlaut
   words and their context; Return reset the last word. Decoder: p=1.0 on both.
2. **Polluted lexicon.** The web word list contains typos: `teh`, `nich`,
   `dsa`, `hve`, `unr`, `seh`... are "known words", so they are only looked at
   by the (disabled) real-word pass. 15 of 34 such misses are not in the
   Hunspell EN/DE/NL dictionaries.
3. **Compounds.** Clean German text: valid long compounds get "fixed" into a
   neighbour (Zehnjahresvertrag→Einjahresvertrag, Belüftungsanlagen→
   Lüftungsanlagen). Hunspell's compound rules accept all of these.
4. **Weak context.** Fixed largely by the LLM scorer (`adn` after `tommorow`).
5. **Real-word errors** (`have`→`habe`, `blijkt`→`blijft`): need the
   sentence-level pass; Qwen gets `habe` at 0.994, just under the gate.
6. **Candidates out of reach**: >2 edits, spelling (not slip) errors.

The keystroke/apply layer (event tap, synthetic keys, AX read-check, undo,
held Return) is not where quality is lost; the spike validated it and IME /
AX-write alternatives failed. It stays in every option below.

## Options

**A. Keep the pipeline, fix the brain (recommended).**
- Hunspell EN/DE/NL (LibreOffice, compound-aware) as the lexicon: decides
  "is this a word" and supplies candidates. Removes lexicon pollution (2) and
  compound false fixes (3). Frequencies still from wordfreq.
- Qwen3-0.6B-class scorer, asynchronous, in a separate helper process
  (crash-isolated, no network entitlement, unloadable when idle).
- Real-word pass at pauses/sentence end with the LLM (5).
- Spelling-error channel learned from Sander's undos and logged slips (6).
- Effort: ~1 week. Keeps everything that works.

**B. Generative corrector at pauses.** Small LLM or ByT5 rewrites the last
sentence; diff against the typed text; accept only keyboard-plausible edits
with high token confidence. Catches anything, incl. grammar. Risks:
hallucinated edits, 100s of ms per sentence, hard to calibrate to 99.5%,
small models weak in NL/DE. Better as a later sentence-level add-on to A.

**C. Train our own character-level corrector** (NeuSpell/ByT5-style,
noisy→clean, trained on our noise model + Sander's real slips). One model
replaces candidates + scoring, handles compounds and spelling errors.
Weeks of work, GPU training, needs data. Long-term target; A's logs become
its training data.

**D. OS spell services as the engine** (NSSpellChecker / Windows Spell
Checking API). Fast, multilingual, user dictionary. But no usable confidence
score, little context, behaviour differs per OS, so the gate can't be
enforced. At most a candidate source, which Hunspell already gives us the
same way on both OSes.

## First step of A measured (same day)

Hunspell EN/DE/NL as the word check (`--dicts`, proto/trailtype/dicts.py):

| | precision | recall | false / 1k | LLM calls |
|---|---|---|---|---|
| Qwen3-0.6B | 97.2% | 67.0% | 0.91 | 718 |
| Qwen3-0.6B + dictionaries | 97.6% | 65.9% | 0.91 | 350 |

Clean German text (5,780 words, 400 sentences), words changed:
before 17 (incl. compound damage: Zehnjahresvertrag, Bundesarbeitsministerium,
Unvergleichbarkeit), after 12, of which 8 are real typos in the source text.
True false fixes ~4 (0.7/1k), all names/variant spellings.

## Recommendation

A now; C as the long-term model once A has collected real slips; B only if
sentence-level errors remain the main complaint.
