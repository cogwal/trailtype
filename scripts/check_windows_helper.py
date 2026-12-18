"""Check the Windows helper as a process: handshake, Return ordering and exit.

python scripts/check_windows_helper.py HELPER_FOLDER DATA_FOLDER
HELPER_FOLDER holds trailtype-brain.exe only.
Uses synthetic text only and starts no window or hook.
"""
from pathlib import Path
import subprocess
import sys
import threading

TYPED = "R\t1\nP\t1\t1\tI\nB\t1\nP\t1\t2\tthnik\nB\t1\nP\t1\t3\tthis\nB\t1\nF\t1\n"


def spurious_helper(pid):
    processes = subprocess.check_output(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"])
    return f'"{pid}"'.encode() in processes


def start(helper, data):
    proc = subprocess.Popen(
        [str(helper), "--span", "--model", str(data / "model.ttlm"), "--dicts", str(data / "dicts"),
         "--llm", str(data / "llm.gguf"), "--gpu", "0", "--layout", "us-intl", "--staged", "--first-ms", "0"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    watchdog = threading.Timer(90, proc.kill)  # a hang becomes a failure
    watchdog.daemon = True
    watchdog.start()
    return proc


def ask(proc, text):
    proc.stdin.write(text.encode("utf8"))
    proc.stdin.flush()
    return read(proc)


def read(proc):
    lines = []
    while True:
        line = proc.stdout.readline().decode("utf8")
        if not line:
            raise RuntimeError("helper exited")
        if line.strip() == "Q":
            return lines
        lines.append(line)


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name, flush=True)
    return ok


def main():
    folder, data = (Path(a).resolve() for a in sys.argv[1:3])
    helper = folder / "trailtype-brain.exe"
    with start(helper, data) as proc:
        # .NET may write a BOM first. The client terminates that line
        # before the readiness ping. No word may be deferred past D.
        ok = check("BOM line skipped, ready", ask(proc, "\ufeff\nQ\n") == [])
        lines = ask(proc, TYPED + "Q\n")
        ok &= check("synthetic fix before D", len(lines) == 2 and
                    lines[0].startswith("S\t1\t2\t2\tthnik\tthink\t") and lines[1] == "D\t1\n")
        proc.stdin.close()
        ok &= check("exits at end of input", proc.wait(10) == 0)
        ok &= check("no process left", proc.stdout.read() == b"" and
                    not spurious_helper(proc.pid))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
