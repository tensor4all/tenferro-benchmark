#!/usr/bin/env python3
"""Summarize p422.1-3517-keyaki probe TSV rows into median/spread markdown tables and CSV."""

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def quantile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize(rows_path: Path, out_md: Path, out_csv: Path):
    groups = defaultdict(list)
    with rows_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            key = (
                r["version"],
                r["mode"],
                r["b_touch"],
                r["shape"],
                int(r["threads"]),
                r["arm"],
            )
            groups[key].append(r)

    summary_rows = []
    for key in sorted(groups.keys()):
        ver, mode, b_touch, shape, threads, arm = key
        items = groups[key]
        wall = sorted(float(x["wall_ms"]) for x in items)
        gflops = sorted(float(x["gflops"]) for x in items)
        mhz_med = sorted(float(x["mhz_med"]) for x in items)
        mhz_min = min(float(x["mhz_min"]) for x in items)
        act50 = sorted(int(x["active_ge_50pct"]) for x in items)
        act10 = sorted(int(x["active_ge_10pct"]) for x in items)
        cpu_ratio = sorted(float(x["cpu_wall_ratio"]) for x in items)
        minflt = sorted(int(x["minflt"]) for x in items)
        routes = sorted(set(x["route"] for x in items))

        med_ms = statistics.median(wall)
        iqr_ms = quantile(wall, 0.75) - quantile(wall, 0.25)
        min_ms = wall[0]
        max_ms = wall[-1]
        med_gf = statistics.median(gflops)

        summary_rows.append(
            {
                "version": ver,
                "mode": mode,
                "b_touch": b_touch,
                "shape": shape,
                "threads": threads,
                "arm": arm,
                "n_rep": len(items),
                "med_ms": f"{med_ms:.2f}",
                "iqr_ms": f"{iqr_ms:.2f}",
                "min_ms": f"{min_ms:.2f}",
                "max_ms": f"{max_ms:.2f}",
                "med_gflops": f"{med_gf:.1f}",
                "act50_med": f"{int(statistics.median(act50))}",
                "act10_med": f"{int(statistics.median(act10))}",
                "cpu_wall_med": f"{statistics.median(cpu_ratio):.2f}",
                "minflt_med": f"{int(statistics.median(minflt))}",
                "mhz_med": f"{statistics.median(mhz_med):.0f}",
                "mhz_min": f"{mhz_min:.0f}",
                "route": " | ".join(routes),
            }
        )

    fieldnames = [
        "version",
        "mode",
        "b_touch",
        "shape",
        "threads",
        "arm",
        "n_rep",
        "med_ms",
        "iqr_ms",
        "min_ms",
        "max_ms",
        "med_gflops",
        "act50_med",
        "act10_med",
        "cpu_wall_med",
        "minflt_med",
        "mhz_med",
        "mhz_min",
        "route",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)

    lines = [
        "| version | mode | b_touch | shape | threads | arm | n | med_ms | iqr_ms | min..max ms | GF/s | act50 | act10 | cpu/wall | minflt | MHz med/min | route |",
        "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['version']} | {r['mode']} | {r['b_touch']} | {r['shape']} | {r['threads']} | {r['arm']} | "
            f"{r['n_rep']} | {r['med_ms']} | {r['iqr_ms']} | {r['min_ms']}..{r['max_ms']} | {r['med_gflops']} | "
            f"{r['act50_med']} | {r['act10_med']} | {r['cpu_wall_med']} | {r['minflt_med']} | "
            f"{r['mhz_med']}/{r['mhz_min']} | `{r['route']}` |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"usage: {sys.argv[0]} <rows.tsv> <out_table.md> <out_summary.csv>", file=sys.stderr)
        sys.exit(2)
    summarize(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
