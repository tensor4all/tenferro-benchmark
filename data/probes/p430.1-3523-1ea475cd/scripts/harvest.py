#!/usr/bin/env python3
"""Harvest p430.1 tenferro-ops overhead-gate rows on evo2.

Pins:
  BEFORE (previous_head / base): 4611b2d66e55ca9e94ad090841f779bd44930402
  AFTER  (pr_head):              1ea475cd3ca248c08965080c89bb9b59553df6fe

Reads results/<suite>-<label>-<job>/{before,after}/launch-*/rows.tsv,
writes rows.tsv, rows.csv, summary-arms.tsv, table.tsv and table.md.
"""
import argparse
import csv
import pathlib
import statistics

BEFORE = "4611b2d66e55ca9e94ad090841f779bd44930402"
AFTER = "1ea475cd3ca248c08965080c89bb9b59553df6fe"
ROLES = {"previous_head": ("BEFORE", BEFORE), "pr_head": ("AFTER", AFTER)}
SUITE_ORDER = {"ops": 0, "contraction": 1}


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
    for p in sorted(D.glob("results/*/*/launch-*/rows.tsv")):
        cell_dir = p.parents[2]
        cell_name = cell_dir.name
        if not include_rehearsal and "rehearsal" in cell_name:
            continue
        meta = read_meta(p.parent / "meta.txt")
        with p.open(newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                row["cell_dir"] = cell_name
                row["cell_label"] = meta.get("cell_label", row.get("cell_label", ""))
                row["job_meta"] = meta.get("job", row.get("job", ""))
                row["revision_role"] = meta.get("revision_role", row.get("revision_role", ""))
                rows.append(row)
    for r in rows:
        role = r.get("revision_role") or ""
        if role in ROLES:
            r["side_label"] = ROLES[role][0]
            r["revision"] = ROLES[role][1]
        else:
            r["side_label"] = r.get("side", "").upper()
        if not r.get("limit_ns"):
            row = r.get("row", "")
            if row == "neg n=4" or row == "matmul 2x2 bare=plan":
                r["limit_ns"] = "60"
        r["is_gate"] = "yes" if r.get("limit_ns") else "no"
        r["primary_metric"] = "diff_median_ns" if r.get("limit_ns") else "ours_median_ns"
    rows.sort(key=lambda r: (
        0 if r.get("side_label") == "BEFORE" else 1,
        r.get("cell_dir", ""),
        int(r.get("launch", "0") or 0),
        SUITE_ORDER.get(r.get("suite", ""), 9),
        r.get("row", ""),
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
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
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
        key = (r.get("suite", ""), r.get("row", ""))
        if key not in groups:
            groups[key] = {"BEFORE": [], "AFTER": []}
            order.append(key)
        side = r.get("side_label", "")
        if side in ("BEFORE", "AFTER"):
            groups[key][side].append(r)

    arms_cols = [
        "suite", "row", "arm", "n_launches",
        "ours_median_ns_median", "ours_median_ns_min", "ours_median_ns_max",
        "bare_median_ns_median", "bare_median_ns_min", "bare_median_ns_max",
        "diff_median_ns_median", "diff_median_ns_min", "diff_median_ns_max",
        "aa_median_abs_ns_median", "aa_median_abs_ns_min", "aa_median_abs_ns_max",
        "PASS", "FAIL", "INVALID", "mhz_median", "mhz_min",
    ]
    arms_out = []
    table_out = []
    for suite, row in order:
        g = groups[(suite, row)]
        stats = {}
        for side in ("BEFORE", "AFTER"):
            rs = g[side]
            if not rs:
                continue
            rec = {"suite": suite, "row": row, "arm": side, "n_launches": str(len(rs))}
            for c in ("ours_median_ns", "bare_median_ns", "diff_median_ns", "aa_median_abs_ns"):
                v = med([r.get(c) for r in rs])
                rec[c + "_median"] = fmt(v)
                vals = [float(r[c]) for r in rs if r.get(c, "") not in ("", None)]
                rec[c + "_min"] = fmt(min(vals)) if vals else ""
                rec[c + "_max"] = fmt(max(vals)) if vals else ""
            rec["PASS"] = str(sum(1 for r in rs if r.get("gate") == "PASS"))
            rec["FAIL"] = str(sum(1 for r in rs if r.get("gate") == "FAIL"))
            rec["INVALID"] = str(sum(1 for r in rs if r.get("valid") != "true"))
            mhzs = [float(r["mhz_median"]) for r in rs if r.get("mhz_median")]
            rec["mhz_median"] = fmt(statistics.median(mhzs), 1) if mhzs else ""
            rec["mhz_min"] = fmt(min(mhzs), 1) if mhzs else ""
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
        primary_d = diff_d if is_gate else ours_d
        slow1 = primary_d is not None and primary_d > 1.0
        slow3 = primary_d is not None and primary_d > 3.0
        note = ""
        if not g["BEFORE"]:
            note = "AFTER-only"
        elif not g["AFTER"]:
            note = "BEFORE-only"
        table_out.append({
            "suite": suite, "row": row,
            "role": "gate" if is_gate else "report",
            "before_ours_med_ns": fmt(b_ours), "after_ours_med_ns": fmt(a_ours),
            "ours_delta_pct": fmt(ours_d, 2),
            "before_bare_med_ns": fmt(b_bare), "after_bare_med_ns": fmt(a_bare),
            "before_diff_med_ns": fmt(b_diff), "after_diff_med_ns": fmt(a_diff),
            "diff_delta_pct": fmt(diff_d, 2),
            "before_PASS_FAIL_INVALID": f"{b.get('PASS','0')}/{b.get('FAIL','0')}/{b.get('INVALID','0')}" if b else "",
            "after_PASS_FAIL_INVALID": f"{af.get('PASS','0')}/{af.get('FAIL','0')}/{af.get('INVALID','0')}" if af else "",
            "mhz_before": b.get("mhz_median", ""), "mhz_after": af.get("mhz_median", ""),
            "slow_gt1": "yes" if slow1 else ("no" if primary_d is not None else ""),
            "slow_gt3": "yes" if slow3 else ("no" if primary_d is not None else ""),
            "note": note,
        })

    with (D / "summary-arms.tsv").open("w", newline="") as fh:
        fh.write("\t".join(arms_cols) + "\n")
        for rec in arms_out:
            fh.write("\t".join(str(rec.get(c, "")) for c in arms_cols) + "\n")

    table_cols = list(table_out[0].keys()) if table_out else []
    write_rows(table_out, table_cols, "table", D)

    lines = [
        f"BEFORE (previous_head/base): {BEFORE}",
        f"AFTER  (pr_head):            {AFTER}",
        "",
        "Gate rows: ops neg n=4 (limit 60 ns), contraction matmul 2x2 bare=plan (limit 60 ns).",
        "Diff = median of 30 paired block differences (ours - bare); A/A control valid when",
        "<= max(5 ns, 10% of bare median); INVALID is never PASS.",
        "slow_gt1/slow_gt3 compare AFTER vs BEFORE on the row's primary metric",
        "(diff_median_ns for gate rows, ours_median_ns otherwise).",
        "",
    ]
    if table_out:
        hdr = ["suite", "row", "role", "before_ours_med_ns", "after_ours_med_ns", "ours_delta_pct",
               "before_bare_med_ns", "after_bare_med_ns", "before_diff_med_ns", "after_diff_med_ns",
               "diff_delta_pct", "before_PASS_FAIL_INVALID", "after_PASS_FAIL_INVALID",
               "mhz_before", "mhz_after", "slow_gt1", "slow_gt3", "note"]
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("| " + " | ".join(["---"] * len(hdr)) + " |")
        for rec in table_out:
            lines.append("| " + " | ".join(str(rec.get(c, "")) for c in hdr) + " |")
    (D / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"harvested {len(rows)} rows from {len(order)} cells")


if __name__ == "__main__":
    main()
