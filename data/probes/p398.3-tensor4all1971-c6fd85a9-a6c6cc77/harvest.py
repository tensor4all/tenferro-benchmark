#!/usr/bin/env python3
"""Concatenate the per-round logs and apply the author's report.py gates."""
import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent


def detect_rounds(results: pathlib.Path) -> int:
    n = 0
    while (results / f"round-{n + 1:02d}" / "run.log").is_file():
        n += 1
    return n


def main() -> int:
    parser = argparse.ArgumentParser(description="Harvest completed p398.3 rounds.")
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Number of contiguous rounds to harvest (default: auto-detect completed rounds).",
    )
    args = parser.parse_args()
    results = ROOT / "results"
    rounds = args.rounds if args.rounds is not None else detect_rounds(results)
    if rounds <= 0:
        print(f"no completed round logs found under {results}", file=sys.stderr)
        return 1
    header = (results / "header.txt").read_text()
    parts = [header]
    for r in range(1, rounds + 1):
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
        [sys.executable, str(ROOT / "report.py"), "--rounds", str(rounds), str(combined), str(table)],
        text=True, capture_output=True,
    )
    (results / "results.md").write_text(proc.stdout + proc.stderr)
    sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
