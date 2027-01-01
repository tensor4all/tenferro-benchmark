#!/usr/bin/env python3
"""Summarize rows.tsv over separate launch-* record dirs (median and range)."""
import csv
import glob
import os
import statistics
import sys

root = sys.argv[1]
paths = sorted(glob.glob(os.path.join(root, "launch-*", "rows.tsv")))
if not paths:
    sys.exit("no launch-*/rows.tsv under " + root)

by_row = {}
launch_rows = {}
for p in paths:
    launch = os.path.basename(os.path.dirname(p))
    with open(p, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            key = row["row"]
            by_row.setdefault(key, []).append(row)
            launch_rows.setdefault(key, []).append((launch, row))

cols = ["ours_median_ns", "bare_median_ns", "diff_median_ns", "aa_median_abs_ns"]
order = ["fft n=4", "fft n=64", "fft n=1024",
         "svd n=2", "svd n=8", "svd n=32",
         "cholesky n=2", "cholesky n=8", "cholesky n=32"]
keys = [k for k in order if k in by_row] + [k for k in by_row if k not in order]

allcols = ["row", "n_launches"]
for c in cols:
    allcols += [c + "_median", c + "_min", c + "_max", c + "_range"]

out_rows = []
for key in keys:
    rows = by_row[key]
    rec = {"row": key, "n_launches": str(len(rows))}
    for c in cols:
        vals = [float(r[c]) for r in rows if r.get(c, "") not in ("", None)]
        if vals:
            rec[c + "_median"] = f"{statistics.median(vals):.1f}"
            rec[c + "_min"] = f"{min(vals):.1f}"
            rec[c + "_max"] = f"{max(vals):.1f}"
            rec[c + "_range"] = f"{max(vals) - min(vals):.1f}"
        else:
            rec[c + "_median"] = rec[c + "_min"] = ""
            rec[c + "_max"] = rec[c + "_range"] = ""
    out_rows.append(rec)

with open(os.path.join(root, "summary.tsv"), "w") as fh:
    fh.write("\t".join(allcols) + "\n")
    for rec in out_rows:
        fh.write("\t".join(rec[c] for c in allcols) + "\n")

with open(os.path.join(root, "launches-diff.tsv"), "w") as fh:
    fh.write("launch\t" + "\t".join(keys) + "\n")
    launches = sorted({l for k in keys for l, _ in launch_rows[k]},
                      key=lambda s: int(s.split("-")[1]))
    lookup = {(l, k): r["diff_median_ns"] for k in keys for l, r in launch_rows[k]}
    for l in launches:
        fh.write(l + "\t" + "\t".join(lookup.get((l, k), "") for k in keys) + "\n")

print(open(os.path.join(root, "summary.tsv")).read())
print(open(os.path.join(root, "launches-diff.tsv")).read())
