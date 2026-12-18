"""Export the Python language model to the binary format the Rust core loads,
and write golden test cases (typed streams + the Python decoder's output).

    python -m trailtype.export --model ../core/data/model.ttlm --golden ../core/data/golden.tsv

Binary format "TTLM" v1, little-endian:
    magic b"TTLM", u32 version
    u32 n_langs, then per lang: u8 len + utf8 code
    u32 n_tokens, per token: u16 len + utf8, u8 flags (bit0 = in lexicon)
    per lang: unigrams   u32 n, (u32 id, f64 freq)*
    per lang: bigrams    u32 n_ctx, per ctx: u32 ctx, u32 total, u32 types, u32 n, (u32 id, u32 count)*
    per lang: char model u32 alphabet, u32 n_tri, (u16 len, utf8, u32 count)*, u32 n_bi, (same)*
"""
from __future__ import annotations

import argparse
import random
import struct
from pathlib import Path

from .channel import Channel
from .decoder import Decoder
from .evaluate import get_lm, load_sentences
from .keyboard import Keyboard
from .lm import LANGS, LanguageModel, is_word
from .noise import Noise


def _s(f, s: str, width: str = "<H") -> None:
    b = s.encode("utf-8")
    f.write(struct.pack(width, len(b)))
    f.write(b)


def export_model(lm: LanguageModel, path: Path) -> None:
    tokens: dict[str, int] = {}

    def tid(t: str) -> int:
        if t not in tokens:
            tokens[t] = len(tokens)
        return tokens[t]

    for t in ("<s>", "<p>"):
        tid(t)
    for w in sorted(lm.vocab):
        tid(w)
    for l in LANGS:
        for ctx, nxt in lm.bi[l].items():
            tid(ctx)
            for w in nxt:
                tid(w)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"TTLM")
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<I", len(LANGS)))
        for l in LANGS:
            _s(f, l, "<B")
        f.write(struct.pack("<I", len(tokens)))
        for t in tokens:  # insertion order == id order
            _s(f, t)
            f.write(struct.pack("<B", 1 if t in lm.vocab else 0))
        for l in LANGS:
            u = lm.uni[l]
            f.write(struct.pack("<I", len(u)))
            for w, p in u.items():
                f.write(struct.pack("<Id", tokens[w], p))
        for l in LANGS:
            ctxs = [(c, n) for c, n in lm.bi[l].items() if lm.ctx_total[l][c] > 0]
            f.write(struct.pack("<I", len(ctxs)))
            for c, nxt in ctxs:
                items = [(w, n) for w, n in nxt.items() if n > 0]
                f.write(struct.pack("<IIII", tokens[c], lm.ctx_total[l][c], lm.ctx_types[l][c], len(items)))
                for w, n in items:
                    f.write(struct.pack("<II", tokens[w], n))
        for l in LANGS:
            cm = lm.chars[l]
            f.write(struct.pack("<I", len(cm.alphabet)))
            for table in (cm.tri, cm.bi):
                items = [(k, v) for k, v in table.items() if v > 0]
                f.write(struct.pack("<I", len(items)))
                for k, v in items:
                    _s(f, k)
                    f.write(struct.pack("<I", v))


def write_golden(lm: LanguageModel, ud: Path, path: Path, n: int, seed: int, layout: str,
                 dicts: Path | None = None) -> int:
    """One case = 2 lines: 'T' typed tokens, 'P' Python output. Tab-separated.

    With `dicts`, the decoder uses the Hunspell word check and every word it
    asked about is written as 'V<TAB>word<TAB>0|1', so the Rust test can replay
    the same answers without a Hunspell implementation.
    """
    asked: dict[str, bool] = {}
    valid = None
    if dicts is not None:
        from .dicts import Dicts
        d = Dicts(dicts)

        def valid(w: str) -> bool:
            if w not in asked:
                asked[w] = d.valid(w)
            return asked[w]
    dec = Decoder(lm, Channel(Keyboard(layout)), dict_valid=valid)
    kb = dec.channel.kb
    cases = 0
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# layout={layout} seed={seed}\n")
        for lang in ("en", "de", "nl"):
            rng = random.Random(seed)
            sents = load_sentences(ud, lang)
            rng.shuffle(sents)
            noise = Noise(kb, rng)
            for s in sents[:n]:
                typed = [noise.corrupt(t) if is_word(t) and len(t) >= 3 and rng.random() < 0.15 else t
                         for t in s]
                out, _ = dec.run(typed)
                f.write("T\t" + "\t".join(typed) + "\n")
                f.write("P\t" + "\t".join(out) + "\n")
                cases += 1
        for w, v in sorted(asked.items()):
            f.write(f"V\t{w}\t{int(v)}\n")
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ud", type=Path, default=Path.home() / "data/ud")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache/trailtype_lm_sa.pkl")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--golden", type=Path)
    ap.add_argument("--golden-sentences", type=int, default=150)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--layout", default="us-intl")
    ap.add_argument("--dicts", type=Path, help="Hunspell folder, for --golden-dicts")
    ap.add_argument("--golden-dicts", type=Path, help="golden cases decoded with the dictionaries")
    a = ap.parse_args()
    lm = get_lm(a.ud, a.cache)
    export_model(lm, a.model)
    print(f"model: {a.model} ({a.model.stat().st_size / 1e6:.1f} MB)")
    if a.golden:
        n = write_golden(lm, a.ud, a.golden, a.golden_sentences, a.seed, a.layout)
        print(f"golden: {a.golden} ({n} cases)")
    if a.golden_dicts and a.dicts:
        n = write_golden(lm, a.ud, a.golden_dicts, a.golden_sentences, a.seed, a.layout, a.dicts)
        print(f"golden with dictionaries: {a.golden_dicts} ({n} cases)")


if __name__ == "__main__":
    main()
