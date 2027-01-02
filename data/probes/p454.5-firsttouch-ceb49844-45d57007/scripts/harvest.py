#!/usr/bin/env python3
"""Harvest p454.5 evo2 rows into summary.tsv and summary.md.

Run on evo2 from the work folder:  python3 scripts/harvest.py
Reads results/cells-*/rows.tsv, writes results/summary.tsv and results/summary.md.
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main():
    rows = []
    for p in sorted(RESULTS.glob("cells-*/rows.tsv")):
        with p.open() as f:
            rows.extend(csv.DictReader(f, delimiter="\t"))
    if not rows:
        print("no rows found", file=sys.stderr)
        sys.exit(1)

    groups = defaultdict(list)
    for r in rows:
        key = (
            r["suite"],
            r["arm"],
            r["op"],
            r["shape_label"],
            r["m"], r["k"], r["n"],
            r["threads"],
            r["output_mode"],
            r["ft_mode"],
        )
        groups[key].append(r)

    summary = []
    for key, rs in sorted(groups.items()):
        ms = sorted(float(x["elapsed_ms"]) for x in rs)
        flts = sorted(float(x["minflt_per_page"]) for x in rs)
        mhz = sorted(float(x["mhz_med"]) for x in rs)
        med = statistics.median(ms)
        summary.append({
            "suite": key[0],
            "arm": key[1],
            "op": key[2],
            "shape": key[3],
            "m": key[4], "k": key[5], "n": key[6],
            "threads": key[7],
            "output_mode": key[8],
            "ft_mode": key[9],
            "n_rows": len(rs),
            "median_ms": f"{med:.3f}",
            "min_ms": f"{ms[0]:.3f}",
            "max_ms": f"{ms[-1]:.3f}",
            "median_flt_per_page": f"{statistics.median(flts):.3f}",
            "median_mhz": f"{statistics.median(mhz):.1f}",
            "host": rs[0]["host"],
            "nproc": rs[0]["nproc"],
            "git_head": rs[0]["git_head"],
            "bin_sha": rs[0]["bin_sha"],
        })

    cols = ["suite", "arm", "op", "shape", "m", "k", "n", "threads",
            "output_mode", "ft_mode", "n_rows", "median_ms", "min_ms", "max_ms",
            "median_flt_per_page", "median_mhz", "host", "nproc", "git_head", "bin_sha"]
    out_tsv = RESULTS / "summary.tsv"
    with out_tsv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(summary)

    lines = ["# p454.5 evo2 first-touch summary", "",
             "| suite | arm | op | shape | T | out | ft | n | med ms | min..max ms | flt/page | MHz |",
             "|---|---|---|---|---:|---|---|---:|---:|---|---:|---:|"]
    for s in summary:
        lines.append(
            f"| {s['suite']} | {s['arm']} | {s['op']} | {s['shape']} | {s['threads']} | "
            f"{s['output_mode']} | {s['ft_mode']} | {s['n_rows']} | {s['median_ms']} | "
            f"{s['min_ms']}..{s['max_ms']} | {s['median_flt_per_page']} | {s['median_mhz']} |"
        )
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(summary)} summary rows from {len(rows)} raw rows to {out_tsv}")


if __name__ == "__main__":
    main()
