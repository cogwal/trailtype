#!/usr/bin/env python3
"""Exercise the actual macOS helper, isolated from the event tap and all UI.

Run after platform/macos/app/build.sh. Uses only synthetic protocol lines,
the existing local model and the same network sandbox as the Swift client.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "platform/macos/app/dist/trailtype-brain"
SUPPORT = Path.home() / "Library/Application Support/Trailtype"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "probe.jsonl"
        cmd = ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network*)",
               str(HELPER), "--span", "--gpu", "99", "--model", str(SUPPORT / "model.ttlm"),
               "--dicts", str(SUPPORT / "dicts"), "--llm", str(SUPPORT / "llm.gguf"),
               "--trace", str(trace)]
        print("cwd", ROOT, "command", cmd, flush=True)
        phrase = ["I", "still", "need", "tot", "ype", "quite", "nicely"]
        frames = ["Q"]
        for gen in (1, 2):
            frames.append(f"R\t{gen}")
            for i, word in enumerate(phrase, 10):
                frames.extend([f"P\t{gen}\t{i}\t{word}", f"B\t{gen}"])
            frames.append(f"F\t{gen}")
            if gen == 1:
                frames.append("U\ttot ype\tto type")
        # A stale token, a seeded read-only prefix, a withdrawn token and
        # reopened chunk must not yield an edit. Return and ping still reply.
        frames += ["R\t3", "P\t1\t1\twrold", "B\t1", "C\t3\tI still need tot ype ",
                   "P\t3\t20\twrld", "K\t3\t20", "P\t3\t21\tworld", "B\t3",
                   "O\t3", "P\t3\t22\t.", "F\t3", "Q"]
        print("stdin", *frames, sep="\n", flush=True)
        start = time.monotonic()
        result = subprocess.run(cmd, cwd=ROOT, input="\n".join(frames) + "\n",
                                text=True, stdout=subprocess.PIPE, timeout=90, check=True)
        print(f"stdout ({time.monotonic()-start:.3f}s including cold load)", result.stdout, sep="\n")
        replies = result.stdout.splitlines()
        assert replies[0] == "Q"
        assert replies[1].startswith("S\t1\t13\t14\ttot ype\tto type\t"), replies
        assert float(replies[1].split("\t")[-1]) >= 0.995
        assert replies[2:] == ["D\t1", "D\t2", "D\t3", "Q"], replies
        assert not os.stat(trace).st_mode & 0o077
        records = [json.loads(line) for line in trace.read_text().splitlines()]
        assert records and all(0 <= row["posterior"] <= 1.000001 for row in records)
        print(f"PASS: stable IDs, undo veto, seed, withdrawal, reopen, stale generation, "
              f"flush, ping, owner-only JSONL ({len(records)} decisions)")


if __name__ == "__main__":
    main()
