#!/usr/bin/env python3
"""Harvest p445.1 evo2 before/after rows for tenferro-rs#3539.

Reads results/cells-t<1|4>-<job>/{before,after}/launch-*-<suite>/rows.tsv,
writes rows.tsv, rows.csv, summary-arms.tsv, table.tsv, table.csv, table.md.

BEFORE (pr_base): 555aa459d1314bff57befeae1ac8eb0e66e7bb52 with the five
expanded gate example harnesses overlaid from 681245b31c50cc5761f05fabbcbd94d9e6035ff0.
AFTER  (pr_head): 681245b31c50cc5761f05fabbcbd94d9e6035ff0.
"""
import argparse
import csv
import pathlib
import statistics

BEFORE = "555aa459d1314bff57befeae1ac8eb0e66e7bb52"
AFTER = "681245b31c50cc5761f05fabbcbd94d9e6035ff0"
SUITE_ORDER = {"reduce": 0, "indexing": 1, "structural": 2, "softmax": 3, "norm": 4}
OP_ORDER = {"Reduce": 0, "Slice": 1, "Reshape": 2, "Softmax": 3, "Norm": 4}


def read_meta(path):
    meta = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta


def load_rows(D, include_rehearsal=False):
    rows = []
    for p in sorted(D.glob("results/cells-t*/**/launch-*/rows.tsv")):
        cell_dir = p.parents[2]
        cell_name = cell_dir.name
        if not include_rehearsal and "rehearsal" in cell_name:
            continue
        # cells-t<threads>-<job>
        parts = cell_name.split("-")
        thread_job = parts[1] if len(parts) >= 2 else cell_name
        launch_dir = p.parent
        meta = read_meta(launch_dir / "meta.txt")
        with p.open(newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                row["cell_dir"] = cell_name
                row["thread_job"] = thread_job
                row["suite"] = row.get("suite", meta.get("suite", ""))
                row["job_meta"] = meta.get("job", row.get("job", ""))
                row["revision"] = meta.get("revision", row.get("revision", ""))
                row["revision_role"] = meta.get("revision_role", row.get("revision_role", ""))
                row["round"] = meta.get("round", row.get("round", ""))
                row["order"] = meta.get("order", row.get("order", ""))
                row["launch"] = meta.get("launch", row.get("launch", ""))
                row["host"] = meta.get("host", row.get("host", ""))
                row["nproc"] = meta.get("nproc", row.get("nproc", ""))
                row["cpus_allowed_list"] = meta.get("cpus_allowed_list", row.get("cpus_allowed_list", ""))
                row["command"] = meta.get("command", row.get("command", ""))
                row["binary_sha256"] = meta.get("binary_sha256", row.get("binary_sha256", ""))
                for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                          "BLIS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    row[k] = meta.get(k, row.get(k, "UNSET"))
                rows.append(row)
    for r in rows:
        r["side_label"] = "BEFORE" if r.get("side") == "before" else "AFTER"
        r["revision"] = BEFORE if r.get("side") == "before" else AFTER
        r["revision_role"] = "pr_base" if r.get("side") == "before" else "pr_head"
        r["is_gate"] = "yes" if r.get("limit_ns") else "no"
    rows.sort(key=lambda r: (
        0 if r.get("thread_job") == "t1" else 1,
        0 if r.get("side_label") == "BEFORE" else 1,
        r.get("cell_dir", ""),
        int(r.get("launch", "0") or 0),
        SUITE_ORDER.get(r.get("suite", ""), 9),
        int(r.get("n", "0") or 0),
        r.get("case", ""),
    ))
    return rows


def write_rows(rows, cols, stem, D):
    if not rows:
        return
    if not cols:
        cols = list(rows[0].keys())
    with (D / f"{stem}.tsv").open("w", newline="") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "")).replace("\t", " ") for c in cols) + "\n")
    with (D / f"{stem}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def med(vals):
    vals = [float(v) for v in vals if v not in ("", None)]
    return statistics.median(vals) if vals else None


def fmt(v, nd=2):
    return "" if v is None else f"{v:.{nd}f}"


def pct(after, before):
    if after is None or before is None or abs(before) < 1e-9:
        return None
    return (after - before) / abs(before) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--include-rehearsal", action="store_true")
    a = ap.parse_args()
    D = pathlib.Path(a.dir)

    rows = load_rows(D, a.include_rehearsal)
    cols = list(rows[0].keys()) if rows else []
    write_rows(rows, cols, "rows", D)

    groups = {}
    order = []
    for r in rows:
        key = (r.get("thread_job", ""), r.get("suite", ""), r.get("case", ""), r.get("n", ""), r.get("row", ""))
        if key not in groups:
            groups[key] = {"BEFORE": [], "AFTER": []}
            order.append(key)
        side = r.get("side_label", "")
        if side in ("BEFORE", "AFTER"):
            groups[key][side].append(r)

    arms_cols = [
        "thread_job", "suite", "row", "arm", "n_launches",
        "ours_median_ns_median", "ours_median_ns_min", "ours_median_ns_max",
        "bare_median_ns_median", "bare_median_ns_min", "bare_median_ns_max",
        "diff_median_ns_median", "diff_median_ns_min", "diff_median_ns_max",
        "aa_median_abs_ns_median", "aa_median_abs_ns_min", "aa_median_abs_ns_max",
        "PASS", "FAIL", "INVALID",
        "mhz_median", "mhz_p5", "mhz_p95", "mhz_min",
    ]
    arms_out = []
    table_out = []
    for key in order:
        thread_job, suite, case, n, row_name = key
        g = groups[key]
        stats = {}
        for side in ("BEFORE", "AFTER"):
            rs = g[side]
            if not rs:
                continue
            rec = {"thread_job": thread_job, "suite": suite, "row": row_name,
                   "arm": side, "n_launches": str(len(rs))}
            for c in ("ours_median_ns", "bare_median_ns", "diff_median_ns", "aa_median_abs_ns"):
                v = med([r.get(c) for r in rs])
                rec[c + "_median"] = fmt(v)
                vals = [float(r[c]) for r in rs if r.get(c, "") not in ("", None)]
                rec[c + "_min"] = fmt(min(vals)) if vals else ""
                rec[c + "_max"] = fmt(max(vals)) if vals else ""
            rec["PASS"] = str(sum(1 for r in rs if r.get("gate") == "PASS"))
            rec["FAIL"] = str(sum(1 for r in rs if r.get("gate") == "FAIL"))
            rec["INVALID"] = str(sum(1 for r in rs if r.get("valid") != "true"))
            for src, dst, fn in (("mhz_median", "mhz_median", lambda v: fmt(v, 1)),
                                 ("mhz_p5", "mhz_p5", min),
                                 ("mhz_p95", "mhz_p95", max),
                                 ("mhz_min", "mhz_min", min)):
                vals = [float(r[src]) for r in rs if r.get(src, "") not in ("", None)]
                if not vals:
                    rec[dst] = ""
                elif fn is min:
                    rec[dst] = fmt(min(vals), 1)
                elif fn is max:
                    rec[dst] = fmt(max(vals), 1)
                else:
                    rec[dst] = fn(statistics.median(vals), 1)
            arms_out.append(rec)
            stats[side] = rec

        b = stats.get("BEFORE", {})
        af = stats.get("AFTER", {})

        def fnum(rec, key):
            v = rec.get(key, "")
            return float(v) if v not in ("", None) else None

        b_ours, a_ours = fnum(b, "ours_median_ns_median"), fnum(af, "ours_median_ns_median")
        b_diff, a_diff = fnum(b, "diff_median_ns_median"), fnum(af, "diff_median_ns_median")
        b_bare, a_bare = fnum(b, "bare_median_ns_median"), fnum(af, "bare_median_ns_median")
        ours_d = pct(a_ours, b_ours)
        diff_d = pct(a_diff, b_diff)
        is_gate = any(r.get("limit_ns") for r in g["BEFORE"] + g["AFTER"])
        note = ""
        if not g["BEFORE"]:
            note = "AFTER-only"
        elif not g["AFTER"]:
            note = "BEFORE-only"
        table_out.append({
            "thread_job": thread_job, "suite": suite, "op": OP_NAME_FROM_SUITE.get(suite, suite),
            "case": case, "n": n, "row": row_name,
            "role": "gate" if is_gate else "report",
            "before_ours_med_ns": fmt(b_ours), "after_ours_med_ns": fmt(a_ours),
            "ours_delta_pct": fmt(ours_d, 2),
            "before_bare_med_ns": fmt(b_bare), "after_bare_med_ns": fmt(a_bare),
            "before_diff_med_ns": fmt(b_diff), "after_diff_med_ns": fmt(a_diff),
            "diff_delta_pct": fmt(diff_d, 2),
            "before_PASS_FAIL_INVALID": f"{b.get('PASS','0')}/{b.get('FAIL','0')}/{b.get('INVALID','0')}" if b else "",
            "after_PASS_FAIL_INVALID": f"{af.get('PASS','0')}/{af.get('FAIL','0')}/{af.get('INVALID','0')}" if af else "",
            "mhz_before_med_p5_p95": f"{b.get('mhz_median','')}/{b.get('mhz_p5','')}/{b.get('mhz_p95','')}" if b else "",
            "mhz_after_med_p5_p95": f"{af.get('mhz_median','')}/{af.get('mhz_p5','')}/{af.get('mhz_p95','')}" if af else "",
            "slow_gt1_ours": "yes" if (ours_d is not None and ours_d > 1.0) else ("no" if ours_d is not None else ""),
            "slow_gt3_ours": "yes" if (ours_d is not None and ours_d > 3.0) else ("no" if ours_d is not None else ""),
            "slow_gt1_diff": "yes" if (diff_d is not None and diff_d > 1.0) else ("no" if diff_d is not None else ""),
            "slow_gt3_diff": "yes" if (diff_d is not None and diff_d > 3.0) else ("no" if diff_d is not None else ""),
            "note": note,
        })

    with (D / "summary-arms.tsv").open("w", newline="") as fh:
        fh.write("\t".join(arms_cols) + "\n")
        for rec in arms_out:
            fh.write("\t".join(str(rec.get(c, "")) for c in arms_cols) + "\n")

    table_cols = list(table_out[0].keys()) if table_out else []
    write_rows(table_out, table_cols, "table", D)

    lines = [
        f"BEFORE (pr_base): {BEFORE} (five expanded gate examples overlaid from AFTER)",
        f"AFTER  (pr_head): {AFTER}",
        "",
        "Primary columns: ours_delta_pct compares AFTER/BEFORE ours_median_ns;",
        "diff_delta_pct compares AFTER/BEFORE diff_median_ns (ours - bare).",
        "slow_gt1/slow_gt3 compare AFTER vs BEFORE on both metrics.",
        "Gate rows (n=4 of the main case) PASS when diff <= 60 ns and A/A is valid;",
        "INVALID is never PASS.",
        "",
    ]
    for tj in ("t1", "t4"):
        sub = [r for r in table_out if r["thread_job"] == tj]
        if not sub:
            continue
        lines.append(f"## {tj} cell job")
        lines.append("")
        hdr = ["suite", "op", "case", "n", "role",
               "before_ours_med_ns", "after_ours_med_ns", "ours_delta_pct",
               "before_bare_med_ns", "after_bare_med_ns",
               "before_diff_med_ns", "after_diff_med_ns", "diff_delta_pct",
               "before_PASS_FAIL_INVALID", "after_PASS_FAIL_INVALID",
               "mhz_before_med_p5_p95", "mhz_after_med_p5_p95",
               "slow_gt3_ours", "slow_gt3_diff", "note"]
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("| " + " | ".join(["---"] * len(hdr)) + " |")
        for rec in sub:
            lines.append("| " + " | ".join(str(rec.get(c, "")) for c in hdr) + " |")
        lines.append("")
    (D / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"harvested {len(rows)} rows from {len(order)} cells")


OP_NAME_FROM_SUITE = {
    "reduce": "Reduce",
    "indexing": "Slice",
    "structural": "Reshape",
    "softmax": "Softmax",
    "norm": "Norm",
}

if __name__ == "__main__":
    main()
