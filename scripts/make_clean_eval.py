#!/usr/bin/env python3
"""Sample unmodified UD test sentences locally. No downloads or text logging.

    python3 scripts/make_clean_eval.py > bench/clean.tsv

Treat *any* change as an intervention. Source text can itself contain typos.
Exclude existing evaluation sentences and deduplicate before sampling.
"""
import argparse
import random
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ud", type=Path, default=Path.home() / "data/ud")
    parser.add_argument("--words", type=int, default=10000, help="minimum per language")
    parser.add_argument("--seed", type=int, default=1216)
    args = parser.parse_args()
    seen = set()
    for path in sorted((Path(__file__).resolve().parents[1] / "eval").glob("*.tsv")):
        for line in path.read_text().splitlines():
            seen.update(" ".join(part.split()) for part in line.split("\t")[:2])
    for lang in ("en", "de", "nl"):
        pool = []
        for path in sorted(args.ud.glob(f"*/{lang}_*-ud-test.conllu")):
            for line in path.read_text().splitlines():
                if not line.startswith("# text = "):
                    continue
                sentence = " ".join(line[9:].split())
                if not sentence or sentence.startswith("#") or sentence in seen:
                    continue
                pool.append(sentence)
                seen.add(sentence)
        random.Random(args.seed).shuffle(pool)
        count = 0
        for sentence in pool:
            print(sentence, sentence, sep="\t")
            count += len(sentence.split())
            if count >= args.words:
                break
        if count < args.words:
            sys.exit(f"only {count} words available for {lang}")
        print(f"{lang} {count} words", file=sys.stderr)


if __name__ == "__main__":
    main()
