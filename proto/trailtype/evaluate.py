"""Evaluation harness.

    python -m trailtype.evaluate --ud ~/data/ud --sentences 600 --sweep

Takes held-out sentences (EN, DE, NL and a mixed-language stream), injects
synthetic typos into a fraction of words, runs the streaming decoder and
reports what matters for an invisible assistant:

  * false fixes per 1,000 clean words   (the number that must be ~0)
  * precision of applied fixes          (target >= 99%)
  * recall on typos                     (nice to have)
"""
from __future__ import annotations

import argparse
import pickle
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from .channel import Channel
from .decoder import Decoder, DecoderConfig
from .keyboard import Keyboard
from .lm import LanguageModel, build_default_lm, is_word, tokenize
from .noise import Noise

TEST_FILES = {
    "en": ["UD_English-EWT/en_ewt-ud-test.conllu", "UD_English-GUM/en_gum-ud-test.conllu"],
    "de": ["UD_German-GSD/de_gsd-ud-test.conllu"],
    "nl": ["UD_Dutch-Alpino/nl_alpino-ud-test.conllu", "UD_Dutch-LassySmall/nl_lassysmall-ud-test.conllu"],
}


def load_sentences(ud: Path, lang: str) -> list[list[str]]:
    out = []
    for f in TEST_FILES[lang]:
        with open(ud / f, encoding="utf-8") as fh:
            out += [tokenize(l[9:].strip()) for l in fh if l.startswith("# text = ")]
    return [s for s in out if len(s) >= 4]


@dataclass
class Stats:
    words: int = 0
    typos: int = 0
    fixed_right: int = 0
    fixed_wrong: int = 0     # typo changed, but to the wrong word
    false_fix: int = 0       # clean word changed
    real_word_typos: int = 0
    secs: float = 0.0
    examples: list = field(default_factory=list)
    by_kind: dict = field(default_factory=dict)  # kind -> [right, wrong]

    def add(self, other: "Stats") -> None:
        for k in ("words", "typos", "fixed_right", "fixed_wrong", "false_fix", "real_word_typos", "secs"):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        self.examples += other.examples
        for k, (r, w) in other.by_kind.items():
            a = self.by_kind.setdefault(k, [0, 0])
            a[0] += r
            a[1] += w

    def row(self, name: str) -> str:
        clean = self.words - self.typos
        applied = self.fixed_right + self.fixed_wrong + self.false_fix
        prec = self.fixed_right / applied if applied else 1.0
        rec = self.fixed_right / self.typos if self.typos else 0.0
        fpk = 1000 * self.false_fix / clean if clean else 0.0
        ms = 1000 * self.secs / max(self.words, 1)
        return (f"{name:<8} words={self.words:>6} typos={self.typos:>5} "
                f"precision={prec:6.2%} recall={rec:6.2%} false/1k={fpk:5.2f} "
                f"wrong={self.fixed_wrong:>3} false={self.false_fix:>3} ms/word={ms:5.2f} "
                f"kinds={self.by_kind}")


def run_stream(dec: Decoder, sents: list[list[str]], noise: Noise, rng: random.Random,
               typo_rate: float, collect: int = 0, collect_misses: bool = False) -> Stats:
    st = Stats()
    gold: list[str] = []
    typed: list[str] = []
    for s in sents:
        for tok in s:
            gold.append(tok)
            if is_word(tok) and len(tok) >= 3 and rng.random() < typo_rate:
                typed.append(noise.corrupt(tok))
            else:
                typed.append(tok)
    t0 = time.perf_counter()
    out, fixes = dec.run(typed)
    st.secs = time.perf_counter() - t0
    kind_of = {f.index: f.kind for f in fixes}
    for k in ("word", "real"):
        st.by_kind.setdefault(k, [0, 0])
    for i, (g, t, o) in enumerate(zip(gold, typed, out)):
        if i in kind_of and is_word(g):
            st.by_kind[kind_of[i]][0 if o == g else 1] += 1
        if not is_word(g):
            continue
        st.words += 1
        if t != g:
            st.typos += 1
            if t.lower() in dec.lm.vocab:
                st.real_word_typos += 1
            if o == g:
                st.fixed_right += 1
            elif o != t:
                st.fixed_wrong += 1
                if len(st.examples) < collect:
                    st.examples.append(("WRONG", g, t, o))
            elif len(st.examples) < collect and collect_misses:
                st.examples.append(("MISS" + ("-RW" if t.lower() in dec.lm.vocab else ""), g, t, o))
        elif o != g:
            st.false_fix += 1
            if len(st.examples) < collect:
                st.examples.append(("FALSE", g, t, o))
    return st


def get_lm(ud: Path, cache: Path) -> LanguageModel:
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    lm = build_default_lm(ud)
    lm.candidates("warmup")  # builds the index
    with open(cache, "wb") as f:
        pickle.dump(lm, f, protocol=pickle.HIGHEST_PROTOCOL)
    return lm


def evaluate(dec: Decoder, ud: Path, n: int, typo_rate: float, seed: int, collect: int = 0,
             quiet: bool = False) -> Stats:
    kb = dec.channel.kb
    total = Stats()
    per_lang = {}
    for lang in ("en", "de", "nl"):
        rng = random.Random(seed)
        sents = load_sentences(ud, lang)
        rng.shuffle(sents)
        per_lang[lang] = sents[:n]
        st = run_stream(dec, sents[:n], Noise(kb, rng), rng, typo_rate, collect, collect_misses=collect > 0)
        total.add(st)
        if not quiet:
            print(st.row(lang))
    # mixed stream: language switches every sentence
    rng = random.Random(seed + 1)
    mixed = [s for trio in zip(*(per_lang[l][: n // 3] for l in per_lang)) for s in trio]
    st = run_stream(dec, mixed, Noise(kb, rng), rng, typo_rate, collect)
    total.add(st)
    if not quiet:
        print(st.row("mixed"))
        print(total.row("ALL"))
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ud", type=Path, default=Path.home() / "data/ud")
    ap.add_argument("--dicts", type=Path, help="folder with Hunspell en_US, de_DE_frami, nl_NL")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache/trailtype_lm_sa.pkl")
    ap.add_argument("--sentences", type=int, default=600)
    ap.add_argument("--typo-rate", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--layout", default="us-intl", choices=["us", "us-intl", "de"])
    ap.add_argument("--lag", type=int, default=1)
    ap.add_argument("--tau-word", type=float, default=0.99)
    ap.add_argument("--tau-real", type=float, default=0.995)
    ap.add_argument("--real", action="store_true", help="enable sentence-level real-word pass")
    ap.add_argument("--examples", type=int, default=0)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    a.cache.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    lm = get_lm(a.ud, a.cache)
    print(f"LM ready in {time.time() - t0:.1f}s, vocab={len(lm.vocab)}")
    from .dicts import Dicts
    dv = Dicts(a.dicts).valid if a.dicts else None
    ch = Channel(Keyboard(a.layout))
    if a.sweep:
        for lag in (0, 1):
            for tw in (0.80, 0.90, 0.95, 0.99):
                cfg = DecoderConfig(lag=lag, tau_word=tw, tau_real=a.tau_real, real_word_pass=a.real)
                st = evaluate(Decoder(lm, ch, dict_valid=dv, cfg=cfg), a.ud, a.sentences, a.typo_rate, a.seed, quiet=True)
                print(st.row(f"lag{lag} tau{tw}"))
        return
    cfg = DecoderConfig(lag=a.lag, tau_word=a.tau_word, tau_real=a.tau_real, real_word_pass=a.real)
    st = evaluate(Decoder(lm, ch, dict_valid=dv, cfg=cfg), a.ud, a.sentences, a.typo_rate, a.seed, collect=a.examples)
    for e in st.examples:
        print("  %-5s gold=%-16s typed=%-16s out=%s" % e)


if __name__ == "__main__":
    main()
