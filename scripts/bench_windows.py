"""Windows protocol replay. Run from the repo root. Store only aggregate results."""
import argparse
import csv
import ctypes as c
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import summarize_span


DATA = Path(os.environ["LOCALAPPDATA"]) / "Programs/Trailtype Preview"
FILES = {
    "mixed": ["eval/fast-synth.tsv", "eval/fast-typing.tsv", "eval/live-2026-12-15.tsv"],
    "fresh": [f"eval/fresh-typing/{f}.tsv" for f in ("en", "nl", "de", "mixed", "burst")],
}
FILES["short"] = FILES["mixed"][1:]
# fast-typing and live-* are private real typing, not in the public repo; skipped when absent.
FILES = {k: [f for f in v if Path(f).exists()] for k, v in FILES.items()}
OUT = Path("bench/windows")


def stage(data, name):
    """Median, p95 and maximum in milliseconds of one timing row."""
    row = re.search(re.escape(name) + r" +\d+ +(\d+) +(\d+) +(\d+)", data)
    return [int(x) / 1000 for x in row.groups()] if row else None


def extra(data):
    """First answers count from the space or Return key if a typist was
    simulated, else from the moment the helper reads it. A one-stage run has
    only one answer, its whole decision."""
    first = next(filter(None, (stage(data, n) for n in (
        "typist: key to first answer (flagged)", "stage one: answer ",
        "span: decide (flagged, total)"))), ["", "", ""])
    space = stage(data, "stage one: answer at a space") or ["", "", ""]
    fix = stage(data, "typist: key to fix ") or ["", "", ""]
    late = stage(data, "typist: key to fix, stage two") or ["", "", ""]
    # First answers that only said "not decided yet".
    undecided = sum(int(n) for n in re.findall(r"left for stage two: \w+=(\d+)", data))
    two = re.search(r"stage two: fixes=(\d+) out_of_reach=(\d+)", data)
    command = re.search(r"^command .*$", data, re.M)
    option = lambda k: (re.search(k + r' ("[^"]+"|\S+)', command[0]) or [0, ""])[1] if command else ""
    model = Path(option("--llm").strip('"')).name if command else ""
    enter = stage(data, "typist: Return to D") or ["NA"] * 3
    return [*first, *space[:2], undecided, *(two.groups() if two else ("", "")), *late[:2], *fix,
            int(bool(command and "--staged" in command[0])), option("--pace"),
            option("--threads"), model, *enter]


def summarize():
    with (OUT / "summary.tsv").open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(summarize_span.HEADER + ["load_s", "ac", "cpu_before_pct", "mask",
                        "first_median_ms", "first_p95_ms", "first_max_ms", "space_median_ms", "space_p95_ms",
                        "undecided_first", "late_fixes", "unreachable", "late_median_ms", "late_p95_ms",
                        "fix_median_ms", "fix_p95_ms", "fix_max_ms", "staged", "pace_ms",
                        "threads", "model", "return_median_ms", "return_p95_ms", "return_max_ms"])
        for path in sorted(OUT.glob("*.txt")):
            data = path.read_text(encoding="utf8")
            load = re.search(r"loaded in ([\d.]+)s", data)
            info = re.search(r"AC=(\d+) load_pct=([\d.]+) affinity=(\w+)", data)
            if load and info:
                for row in summarize_span.rows(path):
                    writer.writerow(row + [load[1], *info.groups(), *extra(data)])


def cpu_times():
    times = [c.c_ulonglong() for _ in range(3)]
    if not c.windll.kernel32.GetSystemTimes(*(c.byref(x) for x in times)):
        raise c.WinError()
    return times[0].value, times[1].value + times[2].value


def main():
    if sys.argv[1:] == ["--summary"]:
        summarize()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("suite", choices=FILES)
    parser.add_argument("--exe", default="engine/target/release/tt-span.exe")
    parser.add_argument("--model-file", default=str(DATA / "llm.gguf"))
    parser.add_argument("--mask", type=lambda s: int(s, 0))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--threads-batch", type=int)
    parser.add_argument("--max-cands", type=int)
    parser.add_argument("--beam", type=int)
    parser.add_argument("--left-words", type=int)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--score-tokens", type=int)
    parser.add_argument("--no-rewrite", action="store_true")
    parser.add_argument("--rewrite-steps", type=int)
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--no-late", action="store_true")
    parser.add_argument("--first-ms", type=int)
    parser.add_argument("--return-ms", type=int)
    parser.add_argument("--pace", type=int)
    parser.add_argument("--examples", action="store_true", help="the local .txt then contains text")
    args = parser.parse_args()
    options = ["--gpu", str(args.gpu)]
    for key in ["threads", "threads-batch", "rewrite-steps", "max-cands", "beam", "left-words", "score-tokens",
                "first-ms", "return-ms", "pace"]:
        value = getattr(args, key.replace("-", "_"))
        if value is not None:
            options.extend(["--" + key, str(value)])
    if args.warmup:
        options.append("--warmup")
    if args.prepare:
        options.append("--prepare")
    for key in ["no-rewrite", "staged", "no-late", "examples"]:
        if getattr(args, key.replace("-", "_")):
            options.append("--" + key)
    cmd = [str(Path(args.exe).resolve()), "--model", str(DATA / "model.ttlm"), "--dicts", str(DATA / "dicts"),
           "--llm", args.model_file, "--modes", "full", "--tau", "0.995", "--protocol",
           *options, *FILES[args.suite]]
    OUT.mkdir(exist_ok=True)
    power = c.create_string_buffer(12)
    c.windll.kernel32.GetSystemPowerStatus(power)
    for _ in range(15):
        i, t = cpu_times()
        time.sleep(2)
        idle, total = cpu_times()
        busy = 100 * (1 - (idle - i) / (total - t))
        if busy < 15:
            break
    print(args.name, subprocess.list2cmdline(cmd), flush=True)
    command = "command " + subprocess.list2cmdline(cmd)
    info = f"AC={power.raw[0]} load_pct={busy:.1f} affinity={args.mask}"
    print(info, flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env=dict(os.environ, TT_HUNSPELL_NGRAM="1")) as proc:
        handle = c.c_void_p(int(proc._handle))
        if args.mask and not c.windll.kernel32.SetProcessAffinityMask(handle, args.mask):
            raise c.WinError()
        data = proc.communicate()[0].decode("utf8", "replace")
        counters = (c.c_size_t * 10)()
        if not c.windll.psapi.GetProcessMemoryInfo(handle, counters, c.sizeof(counters)):
            raise c.WinError()
        info += f"\n{counters[1]} maximum resident set size"
        if proc.returncode:
            raise SystemExit(f"evaluation failed {proc.returncode}")
    print(data, info, sep="\n", flush=True)
    (OUT / (args.name + ".txt")).write_text("\n".join([command, data, info, ""]), encoding="utf8")


if __name__ == "__main__":
    main()
