"""Lexicon, candidate index and a small multilingual bigram language model.

Prototype quality on purpose: unigram priors come from `wordfreq` (EN/DE/NL),
bigram statistics from Universal Dependencies treebanks. The decoder only
needs P(word | previous word, language), so this can later be swapped for a
bigger n-gram model or a small local transformer without touching it.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from wordfreq import top_n_list, word_frequency

LANGS = ("en", "de", "nl")
WORD_RE = re.compile(r"^[a-zäöüßéèëïáóúàâêîôûç]+(?:'[a-z]+)?$")


def tokenize(text: str) -> list[str]:
    """Split into word tokens and single punctuation tokens, keeping case."""
    return re.findall(r"[\wäöüÄÖÜß]+(?:'[\w]+)?|[^\w\s]", text)


def is_word(tok: str) -> bool:
    return bool(WORD_RE.match(tok.lower()))


class CharModel:
    """Character trigram model: how word-like is an unknown string?

    Used as the prior for out-of-vocabulary words (names, jargon, new
    compounds), so "Kowalski" stays plausible while "gelijkwaardjg" does not.
    """

    def __init__(self) -> None:
        self.tri: Counter = Counter()
        self.bi: Counter = Counter()
        self.alphabet: set[str] = set()

    def add(self, word: str, count: int = 1) -> None:
        w = "^^" + word.lower() + "$"
        for i in range(2, len(w)):
            self.tri[w[i - 2:i + 1]] += count
            self.bi[w[i - 2:i]] += count
            self.alphabet.add(w[i])

    def logp(self, word: str) -> float:
        w = "^^" + word.lower() + "$"
        v = len(self.alphabet) or 30
        lp = 0.0
        for i in range(2, len(w)):
            lp += math.log((self.tri[w[i - 2:i + 1]] + 0.1) / (self.bi[w[i - 2:i]] + 0.1 * v))
        return lp


class LanguageModel:
    def __init__(self, vocab_per_lang: int = 200_000) -> None:
        self.uni: dict[str, dict[str, float]] = {}
        self.vocab: set[str] = set()
        for lang in LANGS:
            words = [w for w in top_n_list(lang, vocab_per_lang) if is_word(w)]
            self.uni[lang] = {w: word_frequency(w, lang) for w in words}
            self.vocab.update(words)
        self.bi: dict[str, dict[str, Counter]] = {l: defaultdict(Counter) for l in LANGS}
        self.ctx_total: dict[str, Counter] = {l: Counter() for l in LANGS}
        self.ctx_types: dict[str, Counter] = {l: Counter() for l in LANGS}
        self.floor = 1e-9
        self.chars: dict[str, CharModel] = {l: CharModel() for l in LANGS}
        self._index: dict[str, list[str]] | None = None

    # ---------- training ----------
    def add_sentence(self, lang: str, tokens: list[str]) -> None:
        prev = "<s>"
        for tok in tokens:
            w = tok.lower() if is_word(tok) else "<p>"
            if w != "<p>":
                self.chars[lang].add(w)
            if self.bi[lang][prev][w] == 0:
                self.ctx_types[lang][prev] += 1
            self.bi[lang][prev][w] += 1
            self.ctx_total[lang][prev] += 1
            prev = w

    def train_conllu(self, lang: str, path: Path) -> int:
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("# text = "):
                    self.add_sentence(lang, tokenize(line[9:].strip()))
                    n += 1
        return n

    # ---------- scoring ----------
    def p_uni(self, w: str, lang: str) -> float:
        return max(self.uni[lang].get(w, 0.0), self.floor)

    def p(self, w: str, prev: str, lang: str) -> float:
        """Witten-Bell interpolated bigram, backing off to wordfreq unigram."""
        w = w.lower()
        prev = prev.lower() if is_word(prev) else ("<s>" if prev in ("<s>", ".", "!", "?") else "<p>")
        pu = self.p_uni(w, lang)
        total = self.ctx_total[lang][prev]
        if total == 0:
            return pu
        types = self.ctx_types[lang][prev]
        lam = total / (total + types)
        return lam * self.bi[lang][prev][w] / total + (1 - lam) * pu

    def p_mix(self, w: str, prev: str, lang_post: dict[str, float]) -> float:
        return sum(pl * self.p(w, prev, l) for l, pl in lang_post.items())

    def logp_oov(self, w: str, lang_post: dict[str, float]) -> float:
        return math.log(sum(pl * math.exp(self.chars[l].logp(w)) for l, pl in lang_post.items()) + 1e-300)

    SUFFIXES = {
        "en": ("s", "es", "ed", "ing", "'s", "er", "est", "ly"),
        "de": ("e", "en", "er", "es", "em", "n", "s", "st", "te", "ten", "ern"),
        "nl": ("e", "en", "s", "'s", "er", "de", "te", "den", "ten", "st"),
    }
    LINKERS = ("", "s", "e", "en", "n", "es")
    DERIVED_CAP = 3e-7   # common words' inflections are in the lexicon already
    COMPOUND_P = 1e-7

    def derived_logp(self, w: str, lang_post: dict[str, float]) -> float | None:
        """Log prior for an unknown word built from known parts.

        Covers inflections of rarer words (Parteikongress+es) and German/Dutch
        compounds (Umwelt+programm+e) that a fixed word list never fully holds.
        Parts must be well-attested (zipf >= 3) to count.
        """
        w = w.lower()
        known = 1e-6
        p = 0.0
        for lang, pl in lang_post.items():
            u = self.uni[lang]
            for suf in self.SUFFIXES[lang]:
                if len(w) > len(suf) + 3 and w.endswith(suf) and u.get(w[: -len(suf)], 0) >= known:
                    p = max(p, pl * min(0.01 * u[w[: -len(suf)]], self.DERIVED_CAP))
            if lang in ("de", "nl") and len(w) >= 9:
                for i in range(4, len(w) - 3):
                    head = w[i:]
                    ok_head = u.get(head, 0) >= known or any(
                        head.endswith(s) and u.get(head[: -len(s)], 0) >= known for s in ("e", "en", "n", "s", "es"))
                    if not ok_head:
                        continue
                    mod = w[:i]
                    if any(mod.endswith(lk) and len(mod) - len(lk) >= 4 and u.get(mod[: len(mod) - len(lk)], 0) >= known
                           for lk in self.LINKERS):
                        p = max(p, pl * self.COMPOUND_P)
                        break
        return math.log(p) if p > 0 else None

    def max_zipf(self, w: str) -> float:
        f = max(self.uni[l].get(w.lower(), 0.0) for l in LANGS)
        return math.log10(f * 1e9) if f > 0 else 0.0

    # ---------- candidate generation (symmetric delete, SymSpell style) ----------
    def _build_index(self) -> None:
        idx: dict[str, list[str]] = defaultdict(list)
        for w in self.vocab:
            idx[w].append(w)
            for i in range(len(w)):
                idx[w[:i] + w[i + 1:]].append(w)
        self._index = dict(idx)

    @staticmethod
    def _deletes(s: str) -> set[str]:
        return {s[:i] + s[i + 1:] for i in range(len(s))}

    def candidates(self, typed: str, max_edits: int = 2) -> set[str]:
        if self._index is None:
            self._build_index()
        t = typed.lower()
        keys = {t} | self._deletes(t)
        if max_edits >= 2 and len(t) >= 5:
            keys |= {d2 for d in list(keys) for d2 in self._deletes(d)}
        out: set[str] = set()
        for k in keys:
            out.update(self._index.get(k, ()))
        return out


def build_default_lm(ud_root: Path, vocab_per_lang: int = 200_000) -> LanguageModel:
    lm = LanguageModel(vocab_per_lang)
    # Only corpora whose licence allows commercial use (CC BY-SA 4.0). UD_English-GUM
    # (CC BY-NC-SA) and UD_German-HDT (text for academic use only) stay out of the
    # shipped model; see THIRD_PARTY_NOTICES.md.
    sources = {
        "en": ["UD_English-EWT/en_ewt-ud-train.conllu"],
        "de": ["UD_German-GSD/de_gsd-ud-train.conllu"],
        "nl": ["UD_Dutch-Alpino/nl_alpino-ud-train.conllu",
               "UD_Dutch-LassySmall/nl_lassysmall-ud-train.conllu"],
    }
    for lang, files in sources.items():
        for f in files:
            p = ud_root / f
            if p.exists():
                lm.train_conllu(lang, p)
    return lm
