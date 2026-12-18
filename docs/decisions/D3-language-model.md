# D3: language model (open)

## Why now

First live test (2026-12-15): `adn` after a misspelled `tommorow` was not
fixed, and `tommorow` itself wasn't either. Offline repro: the bigram LM gives
weak context after an unknown/rare word, so the posterior falls under the 0.99
threshold; and spelling errors (`tommorow`, two edits) are not keyboard slips,
so the channel model rates them unlikely. Both are LM/context problems.

All options keep the noisy-channel candidates and the confidence gate: the
model only *scores* candidates, it never generates free text (so it can't
hallucinate edits, and the "do nothing when unsure" rule stays enforceable).

| | A. Pretrained small LLM as scorer | B. Purpose-trained tiny reranker | C. Big n-gram (KenLM-style) |
|---|---|---|---|
| What | 0.5–1B multilingual model (e.g. Qwen3-0.6B, Gemma 3 1B, Llama 3.2 1B, MiniLingua), 4-bit, llama.cpp/Metal, scores each candidate in its sentence | 20–80M char/subword transformer trained on EN/DE/NL text with synthetic slips + spelling errors, later Sander's own corrections; input = context + candidate, output = score | 5-gram on large EN/DE/NL corpora, pruned |
| Size on disk | 400–800 MB | 40–150 MB | 300 MB–1 GB |
| Latency per decision (M-series, estimate, to measure) | 15–50 ms (fine at the 2-word lag) | 1–5 ms | < 1 ms |
| RAM | 0.6–1.2 GB | 100–300 MB | 0.3–1 GB |
| Quality expectation | big jump in context; real-word errors become feasible; not typo-aware | best fit long-term (knows slips *and* context); needs a training pipeline and GPU hours | modest gain; no long context |
| Effort to first number | 1–2 days (plug into eval harness) | 1–2 weeks (data, training, eval) | 2–3 days |
| Local-only | yes | yes | yes |

**Recommendation:** A first, as a measured experiment: plug a small pretrained
LLM into the existing eval harness and measure precision/recall/false-fix rate
against today's bigrams. That tells us the ceiling of better context quickly.
Then B as the production target, using A as teacher (distillation) if A's
latency or memory is too high for an always-on background app.

### D. Sequence-to-edit tagger (GECToR-style)

Asked by Sander. GECToR (Grammarly, 2020) runs one encoder pass (BERT/RoBERTa,
110–340M) and tags every token with an edit: `$KEEP`, `$DELETE`,
`$REPLACE_x`, `$APPEND_x`, case/verb-form transforms. Non-autoregressive, so
fast, and it gives a per-token error probability that can be gated.

Fit for Trailtype:
- Good: the per-token "is this wrong?" probability is exactly a confidence
  gate; one pass covers the whole lag window; strong at real-word/grammar
  errors at sentence end (rule 3).
- Bad: released models are English-only, trained on learner-grammar data, not
  keyboard slips; precision on GEC benchmarks is ~70–80%, far below our
  99.5% bar; replacements come from a fixed ~5k-token vocabulary, so typos to
  rare words, names, German compounds can't be produced; subword tokenisation
  of misspellings is weak (known weakness on spelling). Needs right context
  for best results, which we only have at pauses.
- Effort: no EN/DE/NL model exists; we'd train one (multilingual encoder +
  synthetic errors from our noise model), similar effort to B.

Verdict: not as the corrector, but its *detection head* is a good shape for B:
a small encoder that outputs "this token is an error" per position, while the
noisy-channel candidates (keyboard geometry) supply the replacement. That
hybrid is now the proposed design for B.
