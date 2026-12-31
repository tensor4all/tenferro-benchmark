#!/usr/bin/env python3
"""Concatenate the per-round logs and apply the author's report.py gates."""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
ROUNDS = 10


def main() -> int:
    results = ROOT / "results"
    header = (results / "header.txt").read_text()
    parts = [header]
    for r in range(1, ROUNDS + 1):
        log = results / f"round-{r:02d}" / "run.log"
        if not log.is_file():
            print(f"missing {log}", file=sys.stderr)
            return 1
        parts.append(log.read_text())
    parts.append("COMPLETE\n")
    combined = results / "run.log"
    combined.write_text("".join(parts))
    table = results / "results.csv"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "report.py"), str(combined), str(table)],
        text=True, capture_output=True,
    )
    (results / "results.md").write_text(proc.stdout + proc.stderr)
    sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
