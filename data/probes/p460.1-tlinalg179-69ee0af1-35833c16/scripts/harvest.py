#!/usr/bin/env python3
"""Harvest the p455.3 T14 ABBA rows into raw + paired summary tables."""
import argparse
import csv
import glob
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out-prefix", default="harvested")
    ap.add_argument("--launches-per-side", type=int, default=5)
    args = ap.parse_args()

    expected = list(csv.DictReader(open(args.rows, newline="")))
    expected_ids = {
        "|".join([r["suite"], r["case"], r["dtype"], r["shape"], r["threads"]])
        for r in expected
    }

    raw_files = sorted(glob.glob(os.path.join(args.results, "**", "rows-t*.tsv"), recursive=True))
    raw = []
    for path in raw_files:
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                row["_file"] = os.path.relpath(path, args.results)
                raw.append(row)

    raw_out = args.out_prefix + "-rows.tsv"
    fieldnames = list(raw[0].keys()) if raw else []
    with open(raw_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(raw)

    by_key = defaultdict(lambda: {"before": [], "after": []})
    for r in raw:
        by_key[(r["row_id"], r["side"])][r["side"]].append(r)

    summary = []
    for r in expected:
        rid = "|".join([r["suite"], r["case"], r["dtype"], r["shape"], r["threads"]])
        rec = {
            "row_id": rid,
            "suite": r["suite"],
            "case": r["case"],
            "op": r["op"],
            "dtype": r["dtype"],
            "threads": r["threads"],
            "shape": r["shape"],
            "size_bucket": r["size_bucket"],
            "size_label": r["size_label"],
            "frozen_median": r["median"],
            "frozen_unit": r["unit"],
        }
        for side in ("before", "after"):
            rows = by_key[(rid, side)][side]
            ok = [x for x in rows if x["status"] == "ok" and x["value_ms"] not in ("", "nan")]
            rec[f"{side}_n"] = len(rows)
            rec[f"{side}_ok"] = len(ok)
            if ok:
                vals = [float(x["value_ms"]) for x in ok]
                rec[f"{side}_ms_median"] = f"{statistics.median(vals):.9f}"
                rec[f"{side}_ms_min"] = f"{min(vals):.9f}"
                rec[f"{side}_ms_max"] = f"{max(vals):.9f}"
                mhz = [float(x["mhz_median"]) for x in ok if x["mhz_median"] not in ("", "nan")]
                rec[f"{side}_mhz_median"] = f"{statistics.median(mhz):.1f}" if mhz else "nan"
            else:
                rec[f"{side}_ms_median"] = ""
                rec[f"{side}_ms_min"] = ""
                rec[f"{side}_ms_max"] = ""
                rec[f"{side}_mhz_median"] = ""
            errs = sorted({x["error"] for x in rows if x["status"] != "ok" and x["error"]})
            rec[f"{side}_errors"] = "; ".join(errs)[:200]
        if rec["before_ms_median"] and rec["after_ms_median"]:
            b = float(rec["before_ms_median"])
            a = float(rec["after_ms_median"])
            rec["ratio_after_over_before"] = f"{a / b:.6f}" if b else ""
            rec["delta_pct"] = f"{(a / b - 1.0) * 100.0:+.3f}" if b else ""
        else:
            rec["ratio_after_over_before"] = ""
            rec["delta_pct"] = ""
        summary.append(rec)

    sum_out = args.out_prefix + "-summary.tsv"
    with open(sum_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(summary)

    missing = []
    for rid in sorted(expected_ids):
        for side in ("before", "after"):
            if len(by_key[(rid, side)][side]) != args.launches_per_side:
                missing.append((rid, side, len(by_key[(rid, side)][side])))

    md = []
    md.append("# p455.3 T14 frozen rows harvest")
    md.append("")
    md.append(f"- expected rows: {len(expected)}")
    md.append(f"- raw row records: {len(raw)} from {len(raw_files)} files")
    md.append(f"- summary rows: {len(summary)}")
    if missing:
        md.append(f"- rows with launch count != {args.launches_per_side}: {len(missing)}")
        for rid, side, n in missing[:20]:
            md.append(f"  - {rid} {side} launches={n}")
    else:
        md.append(f"- every expected row has {args.launches_per_side} before + {args.launches_per_side} after launches")
    md.append("")
    md.append("| suite | case | dtype | threads | shape | before ms | after ms | ratio | delta % | before ok | after ok | before MHz | after MHz |")
    md.append("|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary:
        md.append(
            "| {suite} | {case} | {dtype} | {threads} | {shape} | {before_ms_median} | {after_ms_median} | "
            "{ratio_after_over_before} | {delta_pct} | {before_ok}/{before_n} | {after_ok}/{after_n} | "
            "{before_mhz_median} | {after_mhz_median} |".format(**r)
        )
    Path(args.out_prefix + "-table.md").write_text("\n".join(md) + "\n")
    print(f"raw={raw_out} ({len(raw)} rows) summary={sum_out} ({len(summary)} rows) missing={len(missing)}")


if __name__ == "__main__":
    main()
