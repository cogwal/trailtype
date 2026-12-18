"""Hunspell dictionaries (LibreOffice, EN/DE/NL) as the "is this a real word" check.

The web word list (wordfreq) contains frequent typos ("teh", "nich", "dsa"),
so being in it doesn't prove a word is right. Hunspell also knows German and
Dutch compound rules, so valid long compounds aren't "fixed" into neighbours.

Dictionaries: https://github.com/LibreOffice/dictionaries (en/en_US,
de/de_DE_frami, nl_NL/nl_NL). Pure-Python lookup via spylls (slow, cached;
the Rust core would use a compiled word list or FST instead).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

FILES = {"en": "en_US", "de": "de_DE_frami", "nl": "nl_NL"}


class Dicts:
    def __init__(self, folder: Path) -> None:
        from spylls.hunspell import Dictionary

        self.d = [Dictionary.from_files(str(folder / f)) for f in FILES.values()]

    @lru_cache(maxsize=500_000)
    def valid(self, word: str) -> bool:
        forms = {word, word.lower(), word[:1].upper() + word[1:].lower()}
        return any(d.lookup(f) for d in self.d for f in forms)

    @lru_cache(maxsize=50_000)
    def suggest(self, word: str, per_dict: int = 4) -> tuple[str, ...]:
        """Hunspell suggestions from all three dictionaries, best first, interleaved."""
        lists = []
        for d in self.d:
            out = []
            for s in d.suggest(word):
                out.append(s)
                if len(out) >= per_dict:
                    break
            lists.append(out)
        merged: list[str] = []
        for k in range(per_dict):
            for lst in lists:
                if k < len(lst) and lst[k] not in merged:
                    merged.append(lst[k])
        return tuple(merged)
