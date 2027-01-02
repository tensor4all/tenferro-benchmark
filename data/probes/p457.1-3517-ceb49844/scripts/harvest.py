#!/usr/bin/env python3
"""Harvest p457.1 keyaki probe rows into summary CSV and Markdown tables."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args()

    groups: dict[tuple[str, str, int, str], list[dict[str, str]]] = defaultdict(list)
    with args.rows.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            key = (row["build"], row["shape"], int(row["threads"]), row["arm"])
            groups[key].append(row)

    summary_rows = []
    for (build, shape, threads, arm), rows in sorted(groups.items()):
        ms = sorted(float(r["wall_ms"]) for r in rows)
        gf = sorted(float(r["gflops"]) for r in rows)
        ru = sorted(int(r["ru_minflt"]) for r in rows)
        fpp = sorted(float(r["flt_per_page"]) for r in rows)
        max_abs = max(float(r["max_abs_diff"]) for r in rows)
        max_rel = max(float(r["max_rel_diff"]) for r in rows)
        mhz_med = statistics.median(float(r["mhz_med"]) for r in rows)
        mhz_min = min(float(r["mhz_min"]) for r in rows)
        act50 = statistics.median(int(r["act50"]) for r in rows)
        cpu_wall = statistics.median(float(r["cpu_wall"]) for r in rows)
        med_ms = statistics.median(ms)
        iqr_ms = percentile(ms, 0.75) - percentile(ms, 0.25)
        summary_rows.append(
            {
                "build": build,
                "shape": shape,
                "threads": threads,
                "arm": arm,
                "n": len(rows),
                "med_ms": f"{med_ms:.3f}",
                "iqr_ms": f"{iqr_ms:.3f}",
                "min_ms": f"{ms[0]:.3f}",
                "max_ms": f"{ms[-1]:.3f}",
                "med_gflops": f"{statistics.median(gf):.2f}",
                "med_ru_minflt": int(statistics.median(ru)),
                "med_flt_per_page": f"{statistics.median(fpp):.3f}",
                "max_abs_diff": f"{max_abs:.3e}",
                "max_rel_diff": f"{max_rel:.3e}",
                "act50": f"{act50:.1f}",
                "cpu_wall": f"{cpu_wall:.2f}",
                "mhz_med": f"{mhz_med:.1f}",
                "mhz_min": f"{mhz_min:.1f}",
                "cpus_allowed": rows[0]["cpus_allowed"],
                "boost": rows[0]["boost"],
                "governor": rows[0]["governor"],
                "alloc_behavior": rows[0]["alloc_behavior"],
                "selected_route": rows[0]["selected_route"],
            }
        )

    fieldnames = list(summary_rows[0].keys()) if summary_rows else []
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)

    md_cols = [
        "build",
        "shape",
        "threads",
        "arm",
        "n",
        "med_ms",
        "iqr_ms",
        "med_gflops",
        "med_ru_minflt",
        "med_flt_per_page",
        "max_abs_diff",
        "act50",
        "mhz_med",
        "cpus_allowed",
        "boost",
        "governor",
        "alloc_behavior",
        "selected_route",
    ]
    lines = [
        "| " + " | ".join(md_cols) + " |",
        "| " + " | ".join("---" for _ in md_cols) + " |",
    ]
    for r in summary_rows:
        lines.append("| " + " | ".join(str(r[c]) for c in md_cols) + " |")
    args.out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(summary_rows)} summary rows to {args.out_csv} and {args.out_md}")


if __name__ == "__main__":
    main()
