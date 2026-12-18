"""False fixes on clean German text, split by words with/without umlauts.

    python -m trailtype.clean_check [--model x.gguf] --sentences 400
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from .channel import Channel
from .decoder import Decoder, DecoderConfig
from .evaluate import get_lm, load_sentences
from .keyboard import Keyboard
from .lm import is_word

UML = set("äöüÄÖÜß")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path)
    ap.add_argument("--ud", type=Path, default=Path.home() / "data/ud")
    ap.add_argument("--dicts", type=Path, help="folder with Hunspell en_US, de_DE_frami, nl_NL")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache/trailtype_lm_sa.pkl")
    ap.add_argument("--sentences", type=int, default=400)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    lm = get_lm(a.ud, a.cache)
    from .dicts import Dicts
    dv = Dicts(a.dicts).valid if a.dicts else None
    ch = Channel(Keyboard("us-intl"))
    if a.model:
        from .llm import LLMDecoder, LLMScorer
        dec = LLMDecoder(lm, ch, dict_valid=dv, cfg=DecoderConfig(), scorer=LLMScorer(a.model))
    else:
        dec = Decoder(lm, ch, dict_valid=dv, cfg=DecoderConfig())
    sents = load_sentences(a.ud, "de")
    random.Random(a.seed).shuffle(sents)
    n = {True: 0, False: 0}
    bad = {True: [], False: []}
    for s in sents[: a.sentences]:
        out, fixes = dec.run(s)
        for g, o in zip(s, out):
            if not is_word(g):
                continue
            u = any(c in UML for c in g)
            n[u] += 1
            if o != g:
                bad[u].append(f"{g}->{o}")
    for u in (True, False):
        print(f"{'umlaut' if u else 'other ':<7} words={n[u]:>6} changed={len(bad[u]):>3} "
              f"per1k={1000 * len(bad[u]) / max(n[u], 1):5.2f}  {bad[u][:40]}")


if __name__ == "__main__":
    main()
