#!/usr/bin/env python3
"""Harvest the p417.1 T12 closing-gate rows on evo2.

Pins:
  BEFORE (previous_head): 1b426e72cb051c60ce54fc140260c2ec1cdd2e23
  AFTER  (pr_head):       0edec2cab3abc6dd0b389f2231221c32a8b64c69

Reads results/{fft,linalg}-launches-*/{before,after}/launch-*/rows.tsv, writes
rows.tsv, rows.csv and table.md in the campaign folder (or argv[1]).
"""
import csv
import glob
import pathlib
import statistics
import sys

D = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent)

BEFORE = "1b426e72cb051c60ce54fc140260c2ec1cdd2e23"
AFTER = "0edec2cab3abc6dd0b389f2231221c32a8b64c69"
ROLES = {"previous_head": ("BEFORE", BEFORE), "pr_head": ("AFTER", AFTER)}
SUITE_ORDER = {"fft": 0, "linalg": 1}
KIND_ORDER = {"fft": 0, "svd": 1, "cholesky": 2}
GATE_LIMITS = {"fft n=4": 60.0, "svd n=2": 200.0, "cholesky n=2": 60.0}


def read_meta(path):
    meta = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta


def load_gate_rows():
    rows = []
    for suite in ("fft", "linalg"):
        for p in sorted(D.glob(f"results/{suite}-launches-*/before/launch-*/rows.tsv")):
            meta = read_meta(p.parent / "meta.txt")
            with p.open(newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    row["suite_dir"] = suite
                    row["revision_role"] = meta.get("revision_role", row.get("revision_role", ""))
                    rows.append(row)
        for p in sorted(D.glob(f"results/{suite}-launches-*/after/launch-*/rows.tsv")):
            meta = read_meta(p.parent / "meta.txt")
            with p.open(newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    row["suite_dir"] = suite
                    row["revision_role"] = meta.get("revision_role", row.get("revision_role", ""))
                    rows.append(row)
    for r in rows:
        role = r.get("revision_role") or ""
        if role in ROLES:
            r["side_label"] = ROLES[role][0]
            r["revision"] = ROLES[role][1]
        else:
            r["side_label"] = r.get("side", "").upper()
        if r.get("suite") == "fft" and r.get("n") == "4":
            r["gate_limit"] = "60"
        elif r.get("suite") == "linalg" and r.get("row") == "svd n=2":
            r["gate_limit"] = "200"
        elif r.get("suite") == "linalg" and r.get("row") == "cholesky n=2":
            r["gate_limit"] = "60"
        else:
            r["gate_limit"] = ""
    rows.sort(key=lambda r: (
        0 if r.get("side_label") == "BEFORE" else 1,
        int(r.get("round", "launch-0").split("-")[-1]) if r.get("round", "").startswith("launch-") else 0,
        SUITE_ORDER.get(r.get("suite", ""), 9),
        KIND_ORDER.get(r.get("kind", ""), 9),
        int(r.get("n", "0") or 0),
    ))
    return rows


def write_rows(rows, cols, stem):
    if not rows:
        return
    if not cols:
        cols = list(rows[0].keys())
    with (D / f"{stem}.tsv").open("w", newline="") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    with (D / f"{stem}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fmt(vals, nd=1):
    vals = [float(v) for v in vals if v not in ("", None)]
    if not vals:
        return ("", "", "")
    med = statistics.median(vals)
    return (f"{med:.{nd}f}", f"{min(vals):.{nd}f}", f"{max(vals):.{nd}f}")


def main():
    gate_rows = load_gate_rows()
    gate_cols = list(gate_rows[0].keys()) if gate_rows else []
    write_rows(gate_rows, gate_cols, "rows")

    lines = [
        f"BEFORE (previous_head): {BEFORE}",
        f"AFTER  (pr_head):       {AFTER}",
        "",
        "Gate rows: FFT n=4 (limit 60 ns), n=64/1024 report; SVD n=2 (limit 200 ns),",
        "n=8/32 report; Cholesky n=2 (limit 60 ns), n=8/32 report. Diff = median of",
        "30 paired block differences (ours - bare); A/A control valid when",
        "<= max(5 ns, 10% of bare median); INVALID is never PASS.",
        "",
        "## Launch summary per arm (10 process launches per arm, alternating)",
        "",
    ]
    if gate_rows:
        lines += [
            "| suite | row | arm | launches | ours med ns | bare med ns | diff med ns | diff min ns | diff max ns | PASS | FAIL | INVALID | MHz med/min |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        keys = []
        for r in gate_rows:
            k = (r.get("suite"), r.get("row"), r.get("side_label"))
            if k not in keys:
                keys.append(k)
        for suite, row, side in keys:
            rs = [r for r in gate_rows if (r.get("suite"), r.get("row"), r.get("side_label")) == (suite, row, side)]
            ours = fmt([r.get("ours_median_ns") for r in rs])
            bare = fmt([r.get("bare_median_ns") for r in rs])
            diff = fmt([r.get("diff_median_ns") for r in rs])
            passes = sum(1 for r in rs if r.get("gate") == "PASS")
            fails = sum(1 for r in rs if r.get("gate") == "FAIL")
            invalid = sum(1 for r in rs if r.get("valid") != "true")
            mhz = [float(r.get("mhz_median")) for r in rs if r.get("mhz_median")]
            mhz_s = f"{statistics.median(mhz):.1f}/{min(mhz):.1f}" if mhz else ""
            lines.append(
                f"| {suite} | {row} | {side} | {len(rs)} | {ours[0]} | {bare[0]} | {diff[0]} | "
                f"{diff[1]} | {diff[2]} | {passes} | {fails} | {invalid} | {mhz_s} |"
            )
    (D / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"harvested {len(gate_rows)} gate rows")


if __name__ == "__main__":
    main()
