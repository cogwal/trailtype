#!/usr/bin/env python3
"""Tabulate one-mode tt-span runs from .txt files in a local directory.

    python3 scripts/summarize_span.py bench/trials > bench/trials/summary.tsv

Use a descriptive filename for each experiment. Timing in the input is in
microseconds. The output is in milliseconds. Skip unrelated .txt files.
"""
import csv
import json
import re
import sys
from pathlib import Path


HEADER = """run mode replay errors clean precision_pct recall_pct false_per_1k
right wrong false fixes restored secs median_ms p95_ms flush_median_ms
flush_p95_ms peak_rss_mib budget_ms timeouts dropped files""".split()


def rows(file):
    text = file.read_text(encoding="utf8")
    sources = re.search(r"typed words, from (.*)", text)
    files = " ".join(json.loads(sources[1])) if sources else ""
    rss = re.search(r"(\d+) +maximum resident set size", text)
    for result in re.finditer(r"^(full|suggest|words) +errors=.*$", text, re.M):
        line = result.group()
        tail = text[result.end():]
        body = re.split(r"^(?:full|suggest|words) +errors=", tail, maxsplit=1, flags=re.M)[0]

        def value(key):
            match = re.search(r"\b" + re.escape(key) + r"= *(n/a|[\d.]+)", line)
            if not match:
                raise ValueError(f"{file}: missing {key}")
            return match[1]

        def times(stage):
            match = re.search(re.escape(stage) + r"\s+\d+\s+(\d+)\s+(\d+)", body)
            if not match:
                return ["", ""]
            return [round(int(x) / 1000, 2) for x in match.groups()]

        audit = re.search(r"^  (protocol|simulation): fixes=(\d+) typo_lines_restored=([\d/]+)",
                          body, re.M)
        budget = re.search(r"helper budget: (\d+)ms timeouts=(\d+) dropped_fixes=(\d+)", body)
        yield [
            file.stem, result[1], audit[1] if audit else "simulation", value("errors"), value("clean"),
            value("precision") if int(value("edits")) else "NA",
            value("recall") if int(value("errors")) else "NA",
            value("false/1k") if int(value("clean")) else "NA",
            value("right"), value("wrong"), value("false"), audit[2] if audit else "",
            audit[3] if audit else "", value("secs"), *times("span: decide (flagged, total)"),
            *times("protocol: Return (helper only)"), int(rss[1]) // 1048576 if rss else "",
            *(budget.groups() if budget else ("", "", "")), files,
        ]


if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        sys.exit("usage: summarize_span.py RESULTS_DIR")
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    out.writerow(HEADER)
    for path in sorted(Path(sys.argv[1]).glob("*.txt")):
        out.writerows(rows(path))
