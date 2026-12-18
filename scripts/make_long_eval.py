#!/usr/bin/env python3
"""Build eval/long-context.tsv: each line of the source eval files gets the
gold (clean) text of the N lines before it as left context, so a bigger
--left-words has something to read. Only the last sentence has slips.

    python3 scripts/make_long_eval.py [N=6] > eval/long-context.tsv
"""
import sys

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
import os

# fast-typing and live-* are private real typing, not in the public repo; skipped when absent.
for path in [p for p in ["eval/fast-synth.tsv", "eval/fast-typing.tsv", "eval/live-2026-12-15.tsv"] if os.path.exists(p)]:
    rows = [l.rstrip("\n").split("\t") for l in open(path, encoding="utf-8") if "\t" in l]
    for i, (typed, gold) in enumerate(rows):
        ctx = " ".join(g for _, g in rows[max(0, i - n):i])
        pre = ctx + " " if ctx else ""
        print(f"{pre}{typed}\t{pre}{gold}")
