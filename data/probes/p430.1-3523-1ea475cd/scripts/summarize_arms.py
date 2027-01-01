#!/usr/bin/env python3
"""Combine per-arm summarize.py output into one table per case and arm."""
import csv
import os
import sys

root = sys.argv[1]
arms = ("before", "after")
cases = []
by = {}
for arm in arms:
    path = os.path.join(root, arm, "summary.tsv")
    if not os.path.exists(path):
        continue
    with open(path, newline="") as fh:
        for rec in csv.DictReader(fh, delimiter="\t"):
            row = rec["row"]
            if row not in cases:
                cases.append(row)
            by[(arm, row)] = rec

cols = [
    "row", "arm", "n_launches",
    "ours_median_ns_median", "ours_median_ns_min", "ours_median_ns_max", "ours_median_ns_range",
    "bare_median_ns_median", "bare_median_ns_min", "bare_median_ns_max", "bare_median_ns_range",
    "diff_median_ns_median", "diff_median_ns_min", "diff_median_ns_max", "diff_median_ns_range",
    "aa_median_abs_ns_median", "aa_median_abs_ns_min", "aa_median_abs_ns_max", "aa_median_abs_ns_range",
]
with open(os.path.join(root, "summary-arms.tsv"), "w") as fh:
    fh.write("\t".join(cols) + "\n")
    for row in cases:
        for arm in arms:
            rec = by.get((arm, row))
            if not rec:
                continue
            out = {"row": row, "arm": arm}
            for c in cols[2:]:
                out[c] = rec.get(c, "")
            fh.write("\t".join(out[c] for c in cols) + "\n")

print(open(os.path.join(root, "summary-arms.tsv")).read())
