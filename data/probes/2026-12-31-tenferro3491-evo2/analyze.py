"""analyze.py <work_root>

Combine results/*/rows.tsv from the tenferro-rs#3491 QR probe into:
  rows.tsv / rows.csv      all timed rows (11 reps per cell per side per round)
  cells/<cell>.tsv         per-cell per-round medians and overall comparison
  summary.md / summary.json before/after medians, ratios, per-round spread
"""
import csv
import json
import math
import pathlib
import statistics
import sys

root = pathlib.Path(sys.argv[1])
results_dir = root / "results"
cells_dir = root / "cells"
cells_dir.mkdir(parents=True, exist_ok=True)

HEADER = [
    "revision",
    "other_revision",
    "side",
    "round",
    "position",
    "cell",
    "op",
    "dtype",
    "shape",
    "threads",
    "engine_threads",
    "rep",
    "ns",
    "mhz_median",
    "mhz_min",
    "mhz_max",
    "freq_samples",
    "host",
    "nproc",
    "nproc_all",
    "governor",
    "boost",
    "job",
    "cpu_list",
]


def median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return float("nan")
    if n % 2 == 0:
        return (vals[n // 2 - 1] + vals[n // 2]) / 2.0
    return vals[n // 2]


def iqr(vals):
    vals = sorted(vals)
    n = len(vals)
    if n < 4:
        return 0.0
    q1 = vals[n // 4]
    q3 = vals[(3 * n) // 4]
    return q3 - q1


all_rows = []
for path in sorted(results_dir.glob("*/rows.tsv")):
    with path.open() as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row.get("cell") == "cell":
                continue
            all_rows.append(row)
            # round position is the cell job round tag (r1..r4)

if not all_rows:
    sys.exit("no result rows found")

for row in all_rows:
    row["_ns"] = float(row["ns"])
    row["_threads"] = int(row["threads"])
    row["_rep"] = int(row["rep"])

all_rows.sort(
    key=lambda r: (
        r["_threads"],
        r["cell"],
        r["side"],
        r["round"],
        r["_rep"],
    )
)

with (root / "rows.tsv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=HEADER, delimiter="\t", extrasaction="ignore")
    w.writeheader()
    w.writerows(all_rows)
with (root / "rows.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=HEADER, extrasaction="ignore")
    w.writeheader()
    w.writerows(all_rows)

# group reps: (threads, cell, side, round) -> rows
groups = {}
for r in all_rows:
    key = (r["_threads"], r["cell"], r["side"], r["round"])
    groups.setdefault(key, []).append(r)

# per-cell per-thread summary
cells = sorted({r["cell"] for r in all_rows})
threads_list = sorted({r["_threads"] for r in all_rows})
rounds = sorted({r["round"] for r in all_rows}, key=lambda x: int(x.lstrip("r")))

summary_rows = []
cell_artifacts = {}
for threads in threads_list:
    for cell in cells:
        cell_rounds = {}
        for side in ("before", "after"):
            for rnd in rounds:
                key = (threads, cell, side, rnd)
                if key not in groups:
                    continue
                vals = [x["_ns"] for x in groups[key]]
                mhz = [float(x["mhz_median"]) for x in groups[key]]
                mhz_min = [float(x["mhz_min"]) for x in groups[key]]
                cell_rounds.setdefault(side, {})[rnd] = {
                    "median_ns": median(vals),
                    "iqr_ns": iqr(vals),
                    "reps": len(vals),
                    "mhz_median": median(mhz),
                    "mhz_min": min(mhz_min),
                }
        if "before" not in cell_rounds or "after" not in cell_rounds:
            continue
        b_meds = [cell_rounds["before"][r]["median_ns"] for r in cell_rounds["before"]]
        a_meds = [cell_rounds["after"][r]["median_ns"] for r in cell_rounds["after"]]
        b_med = median(b_meds)
        a_med = median(a_meds)
        ratio = a_med / b_med
        b_spread = (max(b_meds) - min(b_meds)) / b_med if b_med else 0.0
        a_spread = (max(a_meds) - min(a_meds)) / a_med if a_med else 0.0
        first = next(
            x for x in all_rows if x["_threads"] == threads and x["cell"] == cell
        )
        summary_rows.append(
            {
                "threads": threads,
                "cell": cell,
                "op": first["op"],
                "dtype": first["dtype"],
                "shape": first["shape"],
                "before_revision": next(
                    x["revision"]
                    for x in all_rows
                    if x["_threads"] == threads
                    and x["cell"] == cell
                    and x["side"] == "before"
                ),
                "after_revision": next(
                    x["revision"]
                    for x in all_rows
                    if x["_threads"] == threads
                    and x["cell"] == cell
                    and x["side"] == "after"
                ),
                "before_median_ns": b_med,
                "after_median_ns": a_med,
                "after_over_before": ratio,
                "before_round_medians_ns": b_meds,
                "after_round_medians_ns": a_meds,
                "before_round_spread": b_spread,
                "after_round_spread": a_spread,
                "before_mhz_median": median(
                    [cell_rounds["before"][r]["mhz_median"] for r in cell_rounds["before"]]
                ),
                "after_mhz_median": median(
                    [cell_rounds["after"][r]["mhz_median"] for r in cell_rounds["after"]]
                ),
                "host": first["host"],
                "nproc": first["nproc"],
                "nproc_all": first["nproc_all"],
                "governor": first["governor"],
                "boost": first["boost"],
            }
        )
        # per-cell artifact rows, written once per cell after all threads
        safe = cell.replace("/", "_")
        artifact_rows = cell_artifacts.setdefault(safe, [])
        for side in ("before", "after"):
            for rnd in rounds:
                if rnd not in cell_rounds.get(side, {}):
                    continue
                d = cell_rounds[side][rnd]
                sample = groups[(threads, cell, side, rnd)][0]
                artifact_rows.append(
                    [
                        f"{cell}",
                        str(threads),
                        side,
                        rnd,
                        str(d["reps"]),
                        f"{d['median_ns']:.1f}",
                        f"{d['iqr_ns']:.1f}",
                        f"{d['mhz_median']:.1f}",
                        f"{d['mhz_min']:.1f}",
                        sample["revision"],
                        sample["host"],
                        sample["nproc"],
                        sample["job"],
                    ]
                )

artifact_header = [
    "cell",
    "threads",
    "side",
    "round",
    "reps",
    "median_ns",
    "iqr_ns",
    "mhz_median",
    "mhz_min",
    "revision",
    "host",
    "nproc",
    "job",
]
for safe, artifact_rows in cell_artifacts.items():
    with (cells_dir / f"{safe}.tsv").open("w", newline="") as fh:
        fh.write("\t".join(artifact_header) + "\n")
        for vals in artifact_rows:
            fh.write("\t".join(vals) + "\n")

summary = {
    "before_revision": next(
        (r["revision"] for r in all_rows if r["side"] == "before"), ""
    ),
    "after_revision": next(
        (r["revision"] for r in all_rows if r["side"] == "after"), ""
    ),
    "host": sorted({r["host"] for r in all_rows}),
    "nproc": sorted({r["nproc"] for r in all_rows}),
    "nproc_all": sorted({r["nproc_all"] for r in all_rows}),
    "rows": len(all_rows),
    "threads": threads_list,
    "rounds": rounds,
    "cells": summary_rows,
}
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

lines = []
lines.append("# tenferro-rs#3491 QR PositiveDiagonal probe summary")
lines.append("")
lines.append(f"- BEFORE: `{summary['before_revision']}`")
lines.append(f"- AFTER: `{summary['after_revision']}`")
lines.append(f"- rows: {summary['rows']}  threads: {threads_list}  rounds: {rounds}")
lines.append(f"- host: {summary['host']}  nproc: {summary['nproc']}  nproc_all: {summary['nproc_all']}")
lines.append("")
for threads in threads_list:
    sub = [r for r in summary_rows if r["threads"] == threads]
    if not sub:
        continue
    ratios = [r["after_over_before"] for r in sub]
    geo = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
    lines.append(f"## {threads}T (geomean after/before = {geo:.4f})")
    lines.append("")
    lines.append("| cell | before med ns | after med ns | after/before | before rounds ns | after rounds ns |")
    lines.append("| --- | ---: | ---: | ---: | --- | --- |")
    for r in sub:
        b = ", ".join(f"{x:.1f}" for x in r["before_round_medians_ns"])
        a = ", ".join(f"{x:.1f}" for x in r["after_round_medians_ns"])
        lines.append(
            f"| `{r['cell']}` | {r['before_median_ns']:.1f} | {r['after_median_ns']:.1f} | "
            f"{r['after_over_before']:.4f} | {b} | {a} |"
        )
    lines.append("")
(root / "summary.md").write_text("\n".join(lines) + "\n")
print(f"rows={len(all_rows)} cells={len(cells)} threads={threads_list} rounds={rounds}")
