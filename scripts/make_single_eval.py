#!/usr/bin/env python3
"""Inject one typing slip per sentence into a fresh sample of local UD text.

From the repo root, after make_clean_eval.py, run with
PYTHONHASHSEED=0 PYTHONPATH=proto proto/.venv/bin/python scripts/make_single_eval.py bench/clean.tsv
and redirect stdout to a local TSV. No downloads or text sent to other processes.
"""
import argparse
import random
from pathlib import Path

from trailtype.keyboard import Keyboard
from trailtype.noise import Noise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clean", type=Path, help="exclude the unmodified UD stress sample")
    parser.add_argument("--ud", type=Path, default=Path.home() / "data/ud")
    parser.add_argument("--seed", type=int, default=2749)
    parser.add_argument("--lines", type=int, default=150, help="number per language")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    noise = Noise(Keyboard("us-intl"), rng)
    seen = {line.split("\t")[0] for line in args.clean.read_text().splitlines()}
    for path in (Path(__file__).resolve().parents[1] / "eval").glob("*.tsv"):
        for row in path.read_text().splitlines():
            seen.update(row.split("\t")[:2])
    for lang in ("en", "de", "nl"):
        pool = []
        for path in sorted(args.ud.glob(f"*/{lang}_*-ud-test.conllu")):
            for line in path.read_text().splitlines():
                if line.startswith("# text = "):
                    raw = " ".join(line[9:].split())
                    if raw not in seen and 6 <= len(raw.split()) <= 32:
                        pool.append(raw)
                        seen.add(raw)
        rng.shuffle(pool)
        count = 0
        for row in pool:
            words = row.split()
            targets = [i for i, w in enumerate(words) if w.isalpha() and w.islower() and len(w) > 2]
            if not targets:
                continue
            i = rng.choice(targets)
            words[i] = noise.corrupt(words[i])
            typed = " ".join(words)
            if typed == row:
                continue
            print(typed, row, sep="\t")
            count += 1
            if count == args.lines:
                break
        if count < args.lines:
            raise SystemExit(f"only {count} examples available for {lang}")


if __name__ == "__main__":
    main()
