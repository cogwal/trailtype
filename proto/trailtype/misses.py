"""Why typos are missed: every injected typo classified by the first cause.

    python -m trailtype.misses --dicts ~/data/dicts --model Qwen3-1.7B-Q8_0.gguf --sentences 100

Same streams as evaluate.py (same seed). Each typo is analysed in its own
context (left text as typed, `lag` words of right context; the whole rest of
the sentence, max 12 words, for real-word typos), with the LLM scorer if given.
"""
from __future__ import annotations

import argparse
import collections
import random
from pathlib import Path

from .channel import Channel
from .decoder import DecoderConfig
from .evaluate import get_lm, load_sentences
from .keyboard import Keyboard
from .lm import is_word
from .llm import LLMDecoder, LLMScorer
from .noise import Noise


def edits(a: str, b: str) -> int:
    """Damerau-Levenshtein (optimal string alignment) distance."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            c = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def classify(dec: LLMDecoder, typed: list[str], gold: str, i: int, lang: dict) -> tuple[str, str]:
    t = typed[i]
    g = gold.lower()
    if len(t) < dec.cfg.min_len:
        return "skipped: word under 3 letters", t
    if not dec._eligible(t):
        return "skipped: acronym/camelCase", t
    prev = typed[i - 1] if i > 0 else "<s>"
    if t[:1].isupper() and prev not in ("<s>", ".", "!", "?", ":", '"') and lang.get("de", 0) < 0.5:
        return "skipped: capital mid-sentence (name rule)", t
    valid = dec.dict_valid(t) if dec.dict_valid else None
    z = dec.lm.max_zipf(t)
    trusted = z >= dec.cfg.always_trusted_zipf or (z >= dec.cfg.trusted_zipf and valid is not False)
    real = trusted or bool(valid)
    if real:
        kind = "real word"
        ctx = typed[: min(len(typed), i + 1 + 12)]
    else:
        kind = "non-word"
        ctx = typed[: i + 1 + dec.cfg.lag]
    nxt = ctx[i + 1] if i + 1 < len(ctx) else None
    dec._ctx = (ctx, i)
    base = dec._ngram_hyps(t, prev, nxt, lang, real)
    if g not in base:
        n = edits(t.lower(), g)
        why = "more than 1 edit (real-word pass allows 1)" if real and n > 1 else (
            "more than 2 edits" if n > 2 else "filtered (channel too unlikely / not a dictionary word / undone)")
        return f"{kind}: right word not a candidate, {why}", t
    best, post = dec._posterior(t, prev, nxt, lang, real)
    tau = dec.cfg.tau_real if real else dec.cfg.tau_word
    if best == g:
        if post >= tau:
            return f"{kind}: fixed", t
        return f"{kind}: right word best but under {tau:.1%}", f"{t}->{g} {post:.3f}"
    if best == t.lower():
        return f"{kind}: model prefers what was typed", f"{t} (want {g})"
    return f"{kind}: another word won", f"{t}->{best} (want {g})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--dicts", type=Path, required=True)
    ap.add_argument("--ud", type=Path, default=Path.home() / "data/ud")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache/trailtype_lm_sa.pkl")
    ap.add_argument("--sentences", type=int, default=100)
    ap.add_argument("--typo-rate", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    from .dicts import Dicts
    lm = get_lm(a.ud, a.cache)
    dec = LLMDecoder(lm, Channel(Keyboard("us-intl")), dict_valid=Dicts(a.dicts).valid,
                     cfg=DecoderConfig(real_word_pass=True), scorer=LLMScorer(a.model))
    counts: collections.Counter = collections.Counter()
    examples: dict[str, list] = collections.defaultdict(list)
    for lang in ("en", "de", "nl"):
        rng = random.Random(a.seed)
        sents = load_sentences(a.ud, lang)
        rng.shuffle(sents)
        noise = Noise(dec.channel.kb, rng)
        lp = {l: (0.9 if l == lang else 0.05) for l in ("en", "de", "nl")}
        for s in sents[: a.sentences]:
            typed = []
            for tok in s:
                typed.append(noise.corrupt(tok) if is_word(tok) and len(tok) >= 3 and rng.random() < a.typo_rate else tok)
            for i, (g, t) in enumerate(zip(s, typed)):
                if t != g and is_word(g):
                    c, ex = classify(dec, typed, g, i, lp)
                    counts[c] += 1
                    if len(examples[c]) < 8:
                        examples[c].append(ex)
    total = sum(counts.values())
    print(f"typos: {total}")
    for c, n in counts.most_common():
        print(f"{n:>4} {n / total:6.1%}  {c}   e.g. {examples[c][:6]}")


if __name__ == "__main__":
    main()
