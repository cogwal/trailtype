"""Interactive demo: type a line, see what Trailtype would silently change.

    python -m trailtype.demo
    python -m trailtype.demo "I recieve teh mail adn left ."
"""
from __future__ import annotations

import sys
from pathlib import Path

from .channel import Channel
from .decoder import Decoder
from .evaluate import get_lm
from .keyboard import Keyboard
from .lm import tokenize


def show(dec: Decoder, line: str) -> None:
    toks = tokenize(line)
    out, fixes = dec.run(toks)
    print("  typed :", " ".join(toks))
    print("  result:", " ".join(out))
    for f in fixes:
        print(f"    {f.typed!r} -> {f.fixed!r}  p={f.posterior:.4f} ({f.kind})")
    if not fixes:
        print("    (no change)")


def main() -> None:
    lm = get_lm(Path.home() / "data/ud", Path.home() / ".cache/trailtype_lm_sa.pkl")
    dec = Decoder(lm, Channel(Keyboard("us-intl")))
    if len(sys.argv) > 1:
        show(dec, " ".join(sys.argv[1:]))
        return
    print("Type a sentence (Ctrl-D to quit). End with . so the sentence closes.")
    for line in sys.stdin:
        if line.strip():
            show(dec, line.strip())


if __name__ == "__main__":
    main()
