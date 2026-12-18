#!/usr/bin/env python3
"""Check the frozen drafts against earlier eval text and emit clean controls."""
from pathlib import Path
import sys

EVAL = Path(__file__).resolve().parents[1] / "eval"
SIZES = {"en": 80, "nl": 24, "de": 24, "mixed": 16, "burst": 24}


def key(text):
    return " ".join(text.casefold().replace("’", "'").split())


def controls():
    seen = set()
    for path in EVAL.glob("*.tsv"):
        for line in path.read_text(encoding="utf-8").splitlines():
            seen.update(key(field) for field in line.split("\t")[:2])

    result = []
    for suite, expected in SIZES.items():
        path = EVAL / "fresh-typing" / f"{suite}.tsv"
        start = len(result)
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("#") and "\t" not in line:
                continue
            fields = line.split("\t")
            if len(fields) != 2 or any(not f.strip() or f != f.strip() for f in fields):
                sys.exit(f"{path}:{i} invalid draft")
            typed, gold = fields
            if typed.split() == gold.split() or {key(typed), key(gold)} & seen:
                sys.exit(f"{path}:{i} unchanged or duplicate draft")
            seen.update((key(typed), key(gold)))
            result.append(f"{gold}\t{gold}")
        if len(result) - start != expected:
            sys.exit(f"{path} expected {expected} drafts")
    return result


if __name__ == "__main__":
    print("\n".join(controls()))
