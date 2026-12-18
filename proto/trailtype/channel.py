"""Noisy-channel error model: log P(typed | intended).

A weighted Damerau-Levenshtein alignment where every edit costs -log(p) of
that kind of typing slip. Probabilities depend on keyboard geometry (hitting a
neighbouring key is far more likely than a distant one), doubled letters and
diacritics. Later this gets personal, learned parameters and keystroke timing;
the interface stays the same.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .keyboard import DEAD_KEY_SLIPS, DIACRITIC_BASE, Keyboard


@dataclass
class ChannelParams:
    p_correct: float = 0.985        # per character, no slip
    p_sub_adjacent: float = 0.010
    p_sub_far: float = 0.0003
    p_sub_diacritic: float = 0.020  # ü typed as u
    p_omit: float = 0.004
    p_omit_double: float = 0.012    # "ll" typed as "l"
    p_insert_adjacent: float = 0.006
    p_insert_double: float = 0.006  # "l" typed as "ll"
    p_insert_far: float = 0.0003
    p_transpose: float = 0.010
    p_transpose_cross_hand: float = 0.020  # hands race each other
    p_dead_key: float = 0.010       # US-Intl: umlaut typed where a quote+vowel was meant
    personal: dict = field(default_factory=dict)  # (op, a, b) -> p, learned


class Channel:
    def __init__(self, keyboard: Keyboard, params: ChannelParams | None = None):
        self.kb = keyboard
        self.p = params or ChannelParams()
        lp = math.log
        self.l_ok = lp(self.p.p_correct)
        self._lp = lp

    def _sub(self, intended: str, typed: str) -> float:
        pers = self.p.personal.get(("sub", intended, typed))
        if pers:
            return self._lp(pers)
        if DIACRITIC_BASE.get(intended) == typed:
            return self._lp(self.p.p_sub_diacritic)
        if self.kb.dead_keys and DEAD_KEY_SLIPS.get(typed) == intended:
            return self._lp(self.p.p_dead_key)
        if typed not in self.kb.pos:
            return self._lp(1e-6)  # typed a special key (ß, ü on US layout) on purpose
        if self.kb.adjacent(intended, typed):
            return self._lp(self.p.p_sub_adjacent)
        return self._lp(self.p.p_sub_far)

    def _ins(self, typed: str, prev: str, nxt: str) -> float:
        """Extra keystroke `typed`, between intended chars prev and nxt."""
        if typed not in self.kb.pos and typed not in DIACRITIC_BASE.values():
            return self._lp(1e-6)  # a deliberate special key (ß, é...) is not a slip
        if typed == prev:
            return self._lp(self.p.p_insert_double)
        if (prev and self.kb.adjacent(typed, prev)) or (nxt and self.kb.adjacent(typed, nxt)):
            return self._lp(self.p.p_insert_adjacent)
        return self._lp(self.p.p_insert_far)

    def _omit(self, intended: str, prev: str) -> float:
        if intended == prev:
            return self._lp(self.p.p_omit_double)
        return self._lp(self.p.p_omit)

    def _transpose(self, a: str, b: str) -> float:
        if self.kb.same_hand(a, b):
            return self._lp(self.p.p_transpose)
        return self._lp(self.p.p_transpose_cross_hand)

    def logp(self, typed: str, intended: str) -> float:
        """Best-alignment log-probability of `typed` given `intended`."""
        t, w = typed.lower(), intended.lower()
        n, m = len(w), len(t)
        NEG = -1e9
        # d[i][j]: best log-prob of producing t[:j] from w[:i]
        d = [[NEG] * (m + 1) for _ in range(n + 1)]
        d[0][0] = 0.0
        for i in range(n + 1):
            for j in range(m + 1):
                cur = d[i][j]
                if i == 0 and j == 0:
                    pass
                else:
                    best = NEG
                    if i > 0 and j > 0:
                        step = self.l_ok if w[i - 1] == t[j - 1] else self._sub(w[i - 1], t[j - 1])
                        best = max(best, d[i - 1][j - 1] + step)
                    if i > 0:  # intended char omitted
                        best = max(best, d[i - 1][j] + self._omit(w[i - 1], w[i - 2] if i > 1 else ""))
                    if j > 0:  # extra typed char
                        prev = w[i - 1] if i > 0 else ""
                        nxt = w[i] if i < n else ""
                        best = max(best, d[i][j - 1] + self._ins(t[j - 1], prev, nxt))
                    if (i > 1 and j > 1 and w[i - 1] == t[j - 2] and w[i - 2] == t[j - 1]
                            and w[i - 1] != w[i - 2]):
                        best = max(best, d[i - 2][j - 2] + self._transpose(w[i - 2], w[i - 1]))
                    d[i][j] = best
        return d[n][m]

    def logp_exact(self, word: str) -> float:
        return self.l_ok * len(word)
