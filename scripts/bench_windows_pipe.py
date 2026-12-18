"""Time a synthetic Windows helper request after idle and under contention."""
import argparse
from pathlib import Path
import subprocess
import time

from bench_windows import DATA


def request(proc, draft):
    start = time.perf_counter()
    proc.stdin.write(draft + "Q\n")
    proc.stdin.flush()
    replies = []
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("helper exited")
        if line.strip() == "Q":
            break
        replies.append(line)
    if draft:
        assert any(line.startswith("S\t1\t2\t2\tthnik\tthink\t") for line in replies)
    return round(1000 * (time.perf_counter() - start), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("helper", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--idle", type=int, default=60)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    command = [str(args.helper.resolve()), "--span", "--model", str(DATA / "model.ttlm"),
               "--dicts", str(DATA / "dicts"), "--llm", str(DATA / "llm.gguf"),
               "--gpu", str(args.gpu), "--layout", "us-intl"]
    if args.threads:
        command.extend(["--threads", str(args.threads)])
    draft = "R\t1\nP\t1\t1\tI\nB\t1\nP\t1\t2\tthnik\nB\t1\nP\t1\t3\tthis\nB\t1\nF\t1\n"
    pipes = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                 stderr=subprocess.DEVNULL, text=True, encoding="utf8")
    start = time.perf_counter()
    with subprocess.Popen(command, **pipes) as proc:
        request(proc, "")
        print("ready_ms", round(1000 * (time.perf_counter() - start), 1), flush=True)
        print("cold_then_warm_ms", [request(proc, draft) for _ in range(5)], flush=True)
        time.sleep(args.idle)
        print("idle_s", args.idle, "then_ms", request(proc, draft), flush=True)
        # A second local inference stream, using the same synthetic request.
        with subprocess.Popen(command, **pipes) as other:
            request(other, draft)
            other.stdin.write((draft + "Q\n") * 12)
            other.stdin.flush()
            print("contended_ms", [request(proc, draft) for _ in range(5)], flush=True)
            out, _ = other.communicate()
            assert out.count("Q\n") == 12 and other.returncode == 0


if __name__ == "__main__":
    main()
