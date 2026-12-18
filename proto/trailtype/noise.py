"""Synthetic typo generator, used until we have Sander's own keystroke logs.

The mix of error kinds follows published keystroke studies (substitutions of
neighbouring keys, omissions, insertions, transpositions dominate). Real
personal data will replace this in phase 1; treat results as a lower bound
on how realistic the test is, not as the product's accuracy.
"""
from __future__ import annotations

import random

from .keyboard import DIACRITIC_BASE, Keyboard

KINDS = [("sub", 0.33), ("omit", 0.22), ("insert", 0.20), ("transpose", 0.20), ("diacritic", 0.05)]


class Noise:
    def __init__(self, kb: Keyboard, rng: random.Random) -> None:
        self.kb, self.rng = kb, rng

    def _one(self, w: str) -> str:
        r = self.rng
        kind = r.choices([k for k, _ in KINDS], [p for _, p in KINDS])[0]
        n = len(w)
        if kind == "diacritic":
            idx = [i for i, c in enumerate(w) if c in DIACRITIC_BASE]
            if idx:
                i = r.choice(idx)
                return w[:i] + DIACRITIC_BASE[w[i]] + w[i + 1:]
            kind = "sub"
        if kind == "sub":
            i = r.randrange(n)
            nb = self.kb.neighbours(w[i])
            if nb:
                return w[:i] + r.choice([c for c in nb if c.isalpha()] or nb) + w[i + 1:]
            kind = "omit"
        if kind == "omit" and n > 3:
            i = r.randrange(1, n)  # first letters are rarely dropped
            return w[:i] + w[i + 1:]
        if kind == "transpose" and n > 2:
            i = r.randrange(n - 1)
            if w[i] != w[i + 1]:
                return w[:i] + w[i + 1] + w[i] + w[i + 2:]
        # insert: doubled key or neighbour of an adjacent key
        i = r.randrange(1, n + 1)
        if r.random() < 0.4:
            return w[:i] + w[i - 1] + w[i:]
        nb = [c for c in self.kb.neighbours(w[i - 1]) if c.isalpha()]
        return w[:i] + (r.choice(nb) if nb else w[i - 1]) + w[i:]

    def corrupt(self, word: str) -> str:
        lower = word.lower()
        out = self._one(lower)
        if len(lower) >= 7 and self.rng.random() < 0.15:
            out = self._one(out)
        if word[:1].isupper():
            out = out[:1].upper() + out[1:]
        return out
