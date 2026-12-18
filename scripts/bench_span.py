#!/usr/bin/env python3
"""Benchmark span mode: every LLM x eval file, quality and latency in one table.

    python3 scripts/bench_span.py --llm A.gguf [B.gguf ...] [--tau 0.995]
        [--files eval/x.tsv ...] [--tag NAME] [-- extra tt-span flags]

Build first: (cd engine && cargo build --release --bins --features metal)
Runs engine/target/release/tt-span once per model and file, one at a time.
Needs no network, never starts the app and never replaces the installed model.
Appends one row per run to data/bench/results.tsv (data/ is git-ignored) and
keeps the raw output of each run beside it in data/bench/raw/.
"""
import argparse, datetime, pathlib, re, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUPPORT = pathlib.Path.home() / "Library/Application Support/Trailtype"
# fast-typing and live-* are private real typing, not in the public repo; skipped when absent.
FILES = [f for f in ["eval/fast-synth.tsv", "eval/fast-typing.tsv", "eval/live-2026-12-15.tsv"]
         if (ROOT / f).exists()]
COLS = ("when commit tag llm size_mb tau extra file errors clean precision recall "
        "false_per_1k edits right wrong false flagged decide_med_ms decide_p95_ms "
        "score_med_ms secs max_rss_mb status").split()


def stage(out, name):
    """(median, p95) in ms of one timing row: name, n, median, p95, max, total."""
    m = re.search(re.escape(name) + r"\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)", out)
    return (int(m[2]) / 1000, int(m[3]) / 1000) if m else ("", "")


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", nargs="+", default=[str(SUPPORT / "llm.gguf")])
    ap.add_argument("--files", nargs="+", default=FILES)
    ap.add_argument("--tau", nargs="+", default=["0.995"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per run")
    a = ap.parse_args(argv)

    exe = ROOT / "engine/target/release/tt-span"
    if not exe.exists():
        sys.exit("build first: (cd engine && cargo build --release --bins --features metal)")
    out_dir = ROOT / "data/bench"
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    table = out_dir / "results.tsv"
    if not table.exists():
        table.write_text("\t".join(COLS) + "\n")
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()

    failed = 0
    for llm in a.llm:
        for tau in a.tau:
            for f in a.files:
                name = pathlib.Path(llm).name
                now = datetime.datetime.now()
                cmd = ["/usr/bin/time", "-l", str(exe), "--model", str(SUPPORT / "model.ttlm"),
                       "--dicts", str(SUPPORT / "dicts"), "--llm", llm, "--gpu", "99",
                       "--modes", "full", "--tau", tau, "--examples", "--debug", *extra, f]
                t0 = time.time()
                try:
                    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                                       errors="replace", timeout=a.timeout)
                    out, err, status = p.stdout, p.stderr, "ok" if p.returncode == 0 else f"exit {p.returncode}"
                except subprocess.TimeoutExpired:
                    out, err, status = "", "", "timeout"
                raw = out_dir / "raw" / f"{now:%Y%m%d-%H%M%S-%f}-{name}-{tau}-{pathlib.Path(f).stem}.txt"
                raw.write_text(" ".join(cmd) + "\n" + out + "\n--- stderr ---\n" + err)
                row = dict.fromkeys(COLS, "")
                row.update(when=f"{now:%Y-%m-%d %H:%M:%S}", commit=commit, tag=a.tag, llm=name, tau=tau,
                           extra=" ".join(extra), file=pathlib.Path(f).name, status=status,
                           secs=f"{time.time() - t0:.1f}")
                if pathlib.Path(llm).exists():
                    row["size_mb"] = round(pathlib.Path(llm).stat().st_size / 1e6)
                m = re.search(r"^full .*$", out, re.M)
                if m:
                    for col, key in [("errors", "errors"), ("clean", "clean"), ("precision", "precision"),
                                     ("recall", "recall"), ("false_per_1k", "false/1k"), ("edits", "edits"),
                                     ("right", "right"), ("wrong", "wrong"), ("false", "false"), ("flagged", "flagged")]:
                        v = re.search(r"(?<![\w/])" + re.escape(key) + r"=\s*([\d.]+)", m[0])
                        row[col] = v[1] if v else ""
                    row["decide_med_ms"], row["decide_p95_ms"] = stage(out, "span: decide (flagged, total)")
                    row["score_med_ms"] = stage(out, "span: llm score hypotheses")[0]
                elif status == "ok":
                    row["status"] = "no result row"
                m = re.search(r"(\d+)\s+maximum resident set size", err)
                if m:
                    row["max_rss_mb"] = round(int(m[1]) / 1e6)
                with table.open("a") as h:
                    h.write("\t".join(str(row[c]) for c in COLS) + "\n")
                failed += row["status"] != "ok"
                print(f"{name} tau={tau} {row['file']}: P={row['precision']} R={row['recall']} "
                      f"false/1k={row['false_per_1k']} right/wrong/false={row['right']}/{row['wrong']}/{row['false']} "
                      f"decide={row['decide_med_ms']}/{row['decide_p95_ms']} ms rss={row['max_rss_mb']} MB "
                      f"{row['secs']}s [{row['status']}]", flush=True)
    print(f"table: {table}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
