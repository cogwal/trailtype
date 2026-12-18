"""Physical keyboard geometry.

Key positions are in key-width units, with the usual row stagger. The channel
model uses the distance between keys to decide how plausible a substitution or
an extra keystroke is (fat-finger errors hit neighbours, not random keys).
"""
from __future__ import annotations

import math
from functools import lru_cache

# Row strings and their horizontal offset (stagger) in key widths.
LAYOUTS: dict[str, list[tuple[str, float]]] = {
    "us": [
        ("1234567890-=", 0.0),
        ("qwertyuiop[]", 0.5),
        ("asdfghjkl;'", 0.75),
        ("zxcvbnm,./", 1.25),
    ],
    "us-intl": [  # same geometry as "us"; differs in dead keys (see DEAD_KEY_SLIPS)
        ("1234567890-=", 0.0),
        ("qwertyuiop[]", 0.5),
        ("asdfghjkl;'", 0.75),
        ("zxcvbnm,./", 1.25),
    ],
    "de": [
        ("1234567890ß´", 0.0),
        ("qwertzuiopü+", 0.5),
        ("asdfghjklöä#", 0.75),
        ("<yxcvbnm,.-", 0.25),
    ],
}

# Letters that a user on a US layout types as a base letter (e.g. "u" for "ü")
# when they skip the dead-key / Option combination.
DIACRITIC_BASE = {
    "ä": "a", "ö": "o", "ü": "u", "ß": "s",
    "é": "e", "è": "e", "ë": "e", "ï": "i", "á": "a", "ó": "o", "ú": "u",
}


# US International: `"` is a dead key, so quote + vowel yields an umlaut when the
# user meant a quotation mark ("and -> änd), and a dropped dead key yields the
# bare vowel (für -> fur). typed char -> intended char it is a slip for.
DEAD_KEY_SLIPS = {"ä": "a", "ë": "e", "ï": "i", "ö": "o", "ü": "u", "ÿ": "y"}


class Keyboard:
    def __init__(self, layout: str = "us") -> None:
        if layout not in LAYOUTS:
            raise ValueError(f"unknown layout {layout!r}")
        self.layout = layout
        self.dead_keys = layout == "us-intl"
        self.pos: dict[str, tuple[float, float]] = {}
        for row, (keys, offset) in enumerate(LAYOUTS[layout]):
            for col, ch in enumerate(keys):
                self.pos[ch] = (col + offset, float(row))
        self._distance = lru_cache(maxsize=None)(self._distance_uncached)

    def _distance_uncached(self, a: str, b: str) -> float:
        a = DIACRITIC_BASE.get(a, a) if a not in self.pos else a
        b = DIACRITIC_BASE.get(b, b) if b not in self.pos else b
        pa, pb = self.pos.get(a), self.pos.get(b)
        if pa is None or pb is None:
            return 99.0
        return math.hypot(pa[0] - pb[0], pa[1] - pb[1])

    def distance(self, a: str, b: str) -> float:
        return self._distance(a, b)

    def adjacent(self, a: str, b: str) -> bool:
        return 0.0 < self.distance(a, b) < 1.3

    def neighbours(self, ch: str) -> list[str]:
        return [k for k in self.pos if self.adjacent(ch, k)]

    def same_hand(self, a: str, b: str) -> bool:
        pa, pb = self.pos.get(a), self.pos.get(b)
        if pa is None or pb is None:
            return False
        return (pa[0] - pa[1] * 0.5 < 5.0) == (pb[0] - pb[1] * 0.5 < 5.0)
