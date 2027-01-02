#!/usr/bin/env python3
"""Harvest p454.3b evo2 rows for tenferro-rs#3541 at d9e97e48.

Reads results/cells-t1-<job>/{before,after}/launch-*-<suite>/rows.tsv and
selects the seven small-op rows of the seven-row CPU overhead table:
Reduce sum n=4, Reduce sum_keepdims n=4, Slice slice_step2 n=4,
Reshape reshape n=4, Softmax softmax n=4, Norm layer_norm n=4,
MatMul 2x2 bare=plan.

Two quantities are reported for every row:
  1. the whole call, as #754 reported it: ours / bare on the gate row;
  2. the call minus the kernel:
     - the five op suites: the harness-printed diff_median_ns (ours - bare).
       The harness does not print a separate kernel-only row for these five
       suites; its bare arm is the bare plan/kernel call, so this is exactly
       what the harness gives (no invented subtraction);
     - MatMul 2x2: the harness prints a kernel-only row `matmul 2x2
       bare=one_item` (fixed-size SmallGemm kernel). We pair it per launch
       with the gate row `matmul 2x2 bare=plan`: call_minus_kernel_ns =
       ours_median_ns(bare=plan row) - bare_median_ns(bare=one_item row).
       The harness's own diff_median_ns (ours - bare_plan) is kept as a
       separate column.

BEFORE: e28b504c99660ccd70c4de75fd2aa16b11958847 (PR #3541 base) with the six
        gate example sources overlaid from AFTER.
AFTER:  d9e97e48e63cd078edb5559aee73a21a3fd71940 (PR #3541 head).
"""
import argparse
import csv
import pathlib
import re
import statistics

BEFORE = "e28b504c99660ccd70c4de75fd2aa16b11958847"
AFTER = "d9e97e48e63cd078edb5559aee73a21a3fd71940"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "BLIS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS")
HOME_PREFIX = "/" + "home/"
HOME_RE = re.compile(re.escape(HOME_PREFIX) + r"[^/\s]+/")

SUITES = ("reduce", "indexing", "structural", "softmax", "norm", "contraction")
EXAMPLE_SHA = {
    "reduce": "df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7",
    "indexing": "d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e",
    "structural": "75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459",
    "softmax": "e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a",
    "norm": "d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03",
    "contraction": "297b5524376c31a402db655f9bd1ad3892366d0930c8b64970a1fa5ebffdb86b",
}

TARGETS = [
    ("reduce", "sum", "4"),
    ("reduce", "sum_keepdims", "4"),
    ("indexing", "slice_step2", "4"),
    ("structural", "reshape", "4"),
    ("softmax", "softmax", "4"),
    ("norm", "layer_norm", "4"),
    ("contraction", "matmul", ""),
]
TARGET_SET = set(TARGETS)
KERNEL_ROW = "matmul 2x2 bare=one_item"


def sanitize(s):
    return HOME_RE.sub("~/", str(s))


def read_meta(path):
    meta = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta


def is_target(row):
    suite = row.get("suite", "")
    case = row.get("case", "")
    n = row.get("n", "")
    if suite == "contraction":
        return row.get("row", "") == "matmul 2x2 bare=plan"
    return (suite, case, n) in TARGET_SET


def is_kernel_only(row):
    return row.get("suite") == "contraction" and row.get("row", "") == KERNEL_ROW


def target_index(row):
    if row.get("suite") == "contraction":
        return TARGETS.index(("contraction", "matmul", ""))
    return TARGETS.index((row.get("suite", ""), row.get("case", ""), row.get("n", "")))


def load_rows(D, include_rehearsal=False):
    rows = []
    for p in sorted(D.glob("results/cells-t1-*/**/launch-*/rows.tsv")):
        cell_name = p.parents[2].name
        if not include_rehearsal and "rehearsal" in cell_name:
            continue
        launch_dir = p.parent
        meta = read_meta(launch_dir / "meta.txt")
        with p.open(newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if not (is_target(row) or is_kernel_only(row)):
                    continue
                row["cell_dir"] = cell_name
                row["suite"] = row.get("suite", meta.get("suite", ""))
                row["job_meta"] = meta.get("job", row.get("job", ""))
                row["revision"] = meta.get("revision", row.get("revision", ""))
                row["revision_role"] = meta.get("revision_role", row.get("revision_role", ""))
                row["round"] = meta.get("round", row.get("round", ""))
                row["order"] = meta.get("order", row.get("order", ""))
                row["launch"] = meta.get("launch", row.get("launch", ""))
                row["host"] = meta.get("host", row.get("host", ""))
                row["nproc"] = meta.get("nproc", row.get("nproc", ""))
                row["nproc_all"] = meta.get("nproc_all", row.get("nproc_all", ""))
                row["cpus_allowed_list"] = meta.get("cpus_allowed_list", row.get("cpus_allowed_list", ""))
                row["measured_cpus"] = meta.get("measured_cpus", row.get("measured_cpus", ""))
                row["observer_cpu"] = meta.get("observer_cpu", row.get("observer_cpu", ""))
                row["command"] = sanitize(meta.get("command", row.get("command", "")))
                row["binary_sha256"] = meta.get("binary_sha256", row.get("binary_sha256", ""))
                row["governor"] = meta.get("governor", row.get("governor", ""))
                row["boost"] = meta.get("boost", row.get("boost", ""))
                row["scaling_max_freq"] = meta.get("scaling_max_freq", row.get("scaling_max_freq", ""))
                for k in THREAD_VARS:
                    row[k] = meta.get(k, row.get(k, "UNSET"))
                rows.append(row)
    for r in rows:
        r["side_label"] = "BEFORE" if r.get("side") == "before" else "AFTER"
        r["revision"] = BEFORE if r.get("side") == "before" else AFTER
        r["revision_role"] = "pr_base" if r.get("side") == "before" else "pr_head"
        r["is_gate"] = "yes" if r.get("limit_ns") else "no"
        r["kernel_only"] = "yes" if is_kernel_only(r) else "no"
    rows.sort(key=lambda r: (
        0 if r.get("side_label") == "BEFORE" else 1,
        r.get("cell_dir", ""),
        int(r.get("launch", "0") or 0),
        target_index(r) if is_target(r) else 99,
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


def read_jobs(D):
    p = D / "jobs.tsv"
    if not p.exists():
        return []
    with p.open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def read_binary_shas(D):
    out = {}
    for side in ("before", "after"):
        for suite in SUITES:
            p = D / "bin" / f"{suite}_cpu_overhead_gate-{side}.sha256"
            if p.exists():
                out[(side, suite)] = p.read_text().strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--include-rehearsal", action="store_true")
    a = ap.parse_args()
    D = pathlib.Path(a.dir)

    all_rows = load_rows(D, a.include_rehearsal)
    target_rows = [r for r in all_rows if is_target(r)]
    kernel_rows = [r for r in all_rows if is_kernel_only(r)]

    # Per-launch kernel-only (MatMul 2x2 bare=one_item) bare median, used for
    # the MatMul 2x2 call-minus-kernel column.
    kernel_by_launch = {}
    for r in kernel_rows:
        key = (r.get("cell_dir", ""), r.get("side_label", ""), r.get("launch", ""))
        try:
            kernel_by_launch[key] = float(r.get("bare_median_ns", ""))
        except (TypeError, ValueError):
            pass

    for r in target_rows:
        ours = r.get("ours_median_ns", "")
        diff = r.get("diff_median_ns", "")
        r["call_minus_bare_ns"] = diff
        if r.get("suite") == "contraction":
            key = (r.get("cell_dir", ""), r.get("side_label", ""), r.get("launch", ""))
            k = kernel_by_launch.get(key)
            try:
                r["call_minus_kernel_ns"] = f"{float(ours) - k:.2f}" if k is not None else ""
            except (TypeError, ValueError):
                r["call_minus_kernel_ns"] = ""
        else:
            # The harness prints no separate kernel-only row for the five op
            # suites; its bare arm is the bare plan/kernel call, so use the
            # harness's own diff_median_ns (ours - bare).
            r["call_minus_kernel_ns"] = diff

    cols = list(target_rows[0].keys()) if target_rows else []
    write_rows(target_rows, cols, "rows", D)

    groups = {}
    for r in target_rows:
        key = (r.get("suite", ""), r.get("op", ""), r.get("case", ""), r.get("n", ""), r.get("row", ""))
        groups.setdefault(key, {"BEFORE": [], "AFTER": []})
        side = r.get("side_label", "")
        if side in ("BEFORE", "AFTER"):
            groups[key][side].append(r)

    arms_cols = [
        "suite", "row", "arm", "n_launches",
        "ours_median_ns_median", "ours_median_ns_min", "ours_median_ns_max",
        "bare_median_ns_median", "bare_median_ns_min", "bare_median_ns_max",
        "call_minus_kernel_ns_median", "call_minus_kernel_ns_min", "call_minus_kernel_ns_max",
        "diff_median_ns_median", "diff_median_ns_min", "diff_median_ns_max",
        "aa_median_abs_ns_median", "aa_median_abs_ns_min", "aa_median_abs_ns_max",
        "PASS", "FAIL", "INVALID",
        "mhz_median", "mhz_p5", "mhz_p95", "mhz_min",
    ]
    arms_out = []
    table_out = []
    order = sorted(groups, key=lambda k: (
        TARGETS.index((k[0], k[2], k[3])) if (k[0], k[2], k[3]) in TARGET_SET else 99,
        k[4]))
    for key in order:
        suite, op, case, n, row_name = key
        g = groups[key]
        stats = {}
        for side in ("BEFORE", "AFTER"):
            rs = g[side]
            if not rs:
                continue
            rec = {"suite": suite, "row": row_name, "arm": side, "n_launches": str(len(rs))}
            for c in ("ours_median_ns", "bare_median_ns", "call_minus_kernel_ns",
                      "diff_median_ns", "aa_median_abs_ns"):
                v = med([r.get(c) for r in rs])
                rec[c + "_median"] = fmt(v)
                vals = [float(r[c]) for r in rs if r.get(c, "") not in ("", None)]
                rec[c + "_min"] = fmt(min(vals)) if vals else ""
                rec[c + "_max"] = fmt(max(vals)) if vals else ""
            rec["PASS"] = str(sum(1 for r in rs if r.get("gate") == "PASS"))
            rec["FAIL"] = str(sum(1 for r in rs if r.get("gate") == "FAIL"))
            rec["INVALID"] = str(sum(1 for r in rs if r.get("valid") != "true"))
            for src, dst in (("mhz_median", "mhz_median"), ("mhz_p5", "mhz_p5"),
                             ("mhz_p95", "mhz_p95"), ("mhz_min", "mhz_min")):
                vals = [float(r[src]) for r in rs if r.get(src, "") not in ("", None)]
                if not vals:
                    rec[dst] = ""
                elif dst == "mhz_p5":
                    rec[dst] = fmt(min(vals), 1)
                elif dst == "mhz_p95":
                    rec[dst] = fmt(max(vals), 1)
                elif dst == "mhz_median":
                    rec[dst] = fmt(statistics.median(vals), 1)
                else:
                    rec[dst] = fmt(min(vals), 1)
            arms_out.append(rec)
            stats[side] = rec

        b = stats.get("BEFORE", {})
        af = stats.get("AFTER", {})

        def fnum(rec, k):
            v = rec.get(k, "")
            return float(v) if v not in ("", None) else None

        b_ours, a_ours = fnum(b, "ours_median_ns_median"), fnum(af, "ours_median_ns_median")
        b_bare, a_bare = fnum(b, "bare_median_ns_median"), fnum(af, "bare_median_ns_median")
        b_cmk, a_cmk = fnum(b, "call_minus_kernel_ns_median"), fnum(af, "call_minus_kernel_ns_median")
        b_diff, a_diff = fnum(b, "diff_median_ns_median"), fnum(af, "diff_median_ns_median")
        ours_d = pct(a_ours, b_ours)
        cmk_d = pct(a_cmk, b_cmk)
        diff_d = pct(a_diff, b_diff)
        is_gate = any(r.get("limit_ns") for r in g["BEFORE"] + g["AFTER"])
        first = (g["BEFORE"] + g["AFTER"])[0]
        ratio = (a_ours / b_ours) if (a_ours is not None and b_ours not in (None, 0)) else None
        cmk_ratio = (a_cmk / b_cmk) if (a_cmk is not None and b_cmk not in (None, 0)) else None
        table_out.append({
            "suite": suite, "op": op, "case": case, "n": n, "row": row_name,
            "role": "gate" if is_gate else "report",
            "nproc": first.get("nproc", ""),
            "before_whole_ours_bare_ns": f"{fmt(b_ours)}/{fmt(b_bare)}",
            "after_whole_ours_bare_ns": f"{fmt(a_ours)}/{fmt(a_bare)}",
            "ratio_after_over_before": fmt(ratio, 3),
            "whole_delta_pct": fmt(ours_d, 2),
            "before_call_minus_kernel_ns": fmt(b_cmk),
            "after_call_minus_kernel_ns": fmt(a_cmk),
            "call_minus_kernel_ratio": fmt(cmk_ratio, 3),
            "call_minus_kernel_delta_pct": fmt(cmk_d, 2),
            "before_diff_med_ns": fmt(b_diff), "after_diff_med_ns": fmt(a_diff),
            "diff_delta_pct": fmt(diff_d, 2),
            "before_PASS_FAIL_INVALID": f"{b.get('PASS','0')}/{b.get('FAIL','0')}/{b.get('INVALID','0')}" if b else "",
            "after_PASS_FAIL_INVALID": f"{af.get('PASS','0')}/{af.get('FAIL','0')}/{af.get('INVALID','0')}" if af else "",
            "mhz_before_med_p5_p95": f"{b.get('mhz_median','')}/{b.get('mhz_p5','')}/{b.get('mhz_p95','')}" if b else "",
            "mhz_after_med_p5_p95": f"{af.get('mhz_median','')}/{af.get('mhz_p5','')}/{af.get('mhz_p95','')}" if af else "",
            "slow_gt1_whole": "yes" if (ours_d is not None and ours_d > 1.0) else ("no" if ours_d is not None else ""),
            "slow_gt3_whole": "yes" if (ours_d is not None and ours_d > 3.0) else ("no" if ours_d is not None else ""),
            "slow_gt1_call_minus_kernel": "yes" if (cmk_d is not None and cmk_d > 1.0) else ("no" if cmk_d is not None else ""),
            "slow_gt3_call_minus_kernel": "yes" if (cmk_d is not None and cmk_d > 3.0) else ("no" if cmk_d is not None else ""),
        })

    with (D / "summary-arms.tsv").open("w", newline="") as fh:
        fh.write("\t".join(arms_cols) + "\n")
        for rec in arms_out:
            fh.write("\t".join(str(rec.get(c, "")) for c in arms_cols) + "\n")

    table_cols = list(table_out[0].keys()) if table_out else []
    write_rows(table_out, table_cols, "table", D)

    # Values for the generated README (all from the harvested data / probe).
    bin_shas = read_binary_shas(D)
    jobs = read_jobs(D)
    first = (target_rows[0] if target_rows else {})
    host = first.get("host", "")
    nproc = first.get("nproc", "")
    nproc_all = first.get("nproc_all", "")
    cpus_allowed = first.get("cpus_allowed_list", "")
    measured_cpus = first.get("measured_cpus", "")
    observer_cpu = first.get("observer_cpu", "")
    governor = first.get("governor", "")
    boost = first.get("boost", "")
    maxfreq = first.get("scaling_max_freq", "")
    rustc = first.get("rustc", "")
    cargo = first.get("cargo", "")

    mhz_meds_b = [float(r["mhz_median"]) for r in target_rows
                  if r["side_label"] == "BEFORE" and r.get("mhz_median") not in ("", None)]
    mhz_meds_a = [float(r["mhz_median"]) for r in target_rows
                  if r["side_label"] == "AFTER" and r.get("mhz_median") not in ("", None)]
    mhz_p5_b = [float(r["mhz_p5"]) for r in target_rows
                if r["side_label"] == "BEFORE" and r.get("mhz_p5") not in ("", None)]
    mhz_p5_a = [float(r["mhz_p5"]) for r in target_rows
                if r["side_label"] == "AFTER" and r.get("mhz_p5") not in ("", None)]
    mhz_p95_b = [float(r["mhz_p95"]) for r in target_rows
                 if r["side_label"] == "BEFORE" and r.get("mhz_p95") not in ("", None)]
    mhz_p95_a = [float(r["mhz_p95"]) for r in target_rows
                 if r["side_label"] == "AFTER" and r.get("mhz_p95") not in ("", None)]

    lines = []
    lines.append("# p454.3b — evo2 before/after rows for tenferro-rs#3541 at d9e97e48 (seven small ops)")
    lines.append("")
    lines.append(f"Quiet-host evo2 comparison of `tensor4all/tenferro-rs` PR #3541 new head "
                 f"`{AFTER}` (AFTER) against PR #3541 base `{BEFORE}` (BEFORE; squash of #3539), "
                 f"covering the seven small-op rows of the seven-row CPU overhead table, 1 thread "
                 f"(`taskset -c {measured_cpus}`), 5 launches per arm alternating AB in the same cell job.")
    lines.append("")
    lines.append("Follow-up to p454.3 (tenferro-benchmark#754, a8374462 vs e28b504c). The table "
                 "reports two quantities for every row: **the whole call** as #754 reported it "
                 "(`ours/bare` on the gate row) and **the call minus the kernel**.")
    lines.append("")
    lines.append("## Two columns: whole call and call minus kernel")
    lines.append("")
    lines.append("- **Whole call:** `ours_median_ns/bare_median_ns` from the gate row "
                 "(`matmul 2x2 bare=plan` for MatMul 2x2; `softmax softmax n=4` etc. for the ops), "
                 "median across the 5 launches per arm.")
    lines.append("- **Call minus kernel:**")
    lines.append("  - Five op suites (Reduce, Slice, Reshape, Softmax, Norm): the harness prints no "
                 "separate kernel-only row for these suites; its `bare` arm calls the bare "
                 "plan/kernel on the same input. We therefore report the harness-printed "
                 "`diff_median_ns` (median of the 30 paired per-block `ours - bare` differences), "
                 "exactly what the harness gives; no subtraction is invented.")
    lines.append("  - MatMul 2x2: the harness prints a kernel-only row `matmul 2x2 bare=one_item` "
                 "(fixed-size SmallGemm kernel) alongside the gate row `matmul 2x2 bare=plan`. "
                 "Call minus kernel is `ours_median_ns` (gate row, `bare=plan`) minus "
                 "`bare_median_ns` (`bare=one_item` kernel-only row), paired within the same "
                 "launch and then medianed across the 5 launches. The harness's own "
                 "`diff_median_ns` on the gate row (`ours - bare_plan`) is kept as a separate "
                 "column in the full table.")
    lines.append("")
    lines.append("## Revisions and overlay")
    lines.append("")
    lines.append(f"- **BEFORE (pr_base):** `{BEFORE}` with the six gate example sources overlaid "
                 "from AFTER so the harness is identical in both arms "
                 "(`crates/tenferro-ops/examples/{reduce,indexing,structural,softmax,norm,contraction}_cpu_overhead_gate.rs`).")
    lines.append(f"- **AFTER (pr_head):** `{AFTER}` (tenferro-rs#3541 new head).")
    lines.append("- **Example SHA-256 (identical both arms):**")
    for s in SUITES:
        lines.append(f"  - {s} `{EXAMPLE_SHA[s]}`")
    lines.append("")
    lines.append("## Binaries")
    lines.append("")
    lines.append("Release build, default features, baseline target features, built with "
                 f"`{rustc}`, `{cargo}`, `-j4`, 4 CPUs, 30 min, nice 13000 "
                 "(`logs/build.meta.txt`; SHA-256 verified before every launch):")
    lines.append("")
    lines.append("| suite | BEFORE binary sha256 | AFTER binary sha256 |")
    lines.append("| --- | --- | --- |")
    for s in SUITES:
        bsha = bin_shas.get(("before", s), "")
        asha = bin_shas.get(("after", s), "")
        lines.append(f"| {s} | `{bsha}` | `{asha}` |")
    lines.append("")
    lines.append("## Host and profile")
    lines.append("")
    lines.append(f"- **Host:** evo2 (`{host}`, AMD Ryzen AI MAX+ 395), Slurm partition `perf`, "
                 f"`--exclusive`, `nproc` {nproc}, `nproc_all` {nproc_all}, "
                 f"`Cpus_allowed_list` {cpus_allowed}, measured pin `taskset -c {measured_cpus}`, "
                 f"observer CPU {observer_cpu}. Every row records `nproc={nproc}` in `meta.txt`; "
                 "the table carries it in `nproc`.")
    lines.append(f"- **Fixed power profile:** governor `{governor}`, boost `{boost}`, "
                 f"`scaling_max_freq={maxfreq}`, verified before/after every launch.")
    if mhz_meds_b and mhz_meds_a:
        lines.append("- **MHz per row:** 1 ms `scaling_cur_freq` sampler on observer CPU "
                     f"{observer_cpu}; table columns give median/p5/p95 of the row windows. "
                     f"Row medians range {min(mhz_meds_b):.1f}–{max(mhz_meds_b):.1f} MHz (BEFORE) "
                     f"and {min(mhz_meds_a):.1f}–{max(mhz_meds_a):.1f} MHz (AFTER); "
                     f"p5 minima {min(mhz_p5_b):.1f} / {min(mhz_p5_a):.1f} MHz; "
                     f"p95 maxima {max(mhz_p95_b):.1f} / {max(mhz_p95_a):.1f} MHz.")
    lines.append("")
    lines.append("## Cells (7 rows per launch)")
    lines.append("")
    lines.append("- Reduce: `sum` n=4 (gate, 60 ns limit), `sum_keepdims` n=4 (report).")
    lines.append("- Slice: `slice_step2` n=4 (gate).")
    lines.append("- Reshape: `reshape` n=4 (gate).")
    lines.append("- Softmax: `softmax` n=4 (gate).")
    lines.append("- Norm: `layer_norm` n=4 (gate).")
    lines.append("- MatMul: `matmul 2x2 bare=plan` (gate).")
    lines.append("")
    lines.append("All six suites run in every launch. Five launches per arm per cell: 70 "
                 "harvested rows (7 cells × 5 launches × 2 arms).")
    lines.append("")
    lines.append("## Protocol")
    lines.append("")
    if jobs:
        lines.append("- **Class A Slurm jobs on evo2:**")
        lines.append("")
        lines.append("| kind | cell | job id | dependency | time limit | nice | state | exit | runtime |")
        lines.append("| --- | --- | --- | --- | --- | ---: | --- | --- | --- |")
        for j in jobs:
            lines.append("| {kind} | {cell} | {job_id} | {dependency} | {time_limit} | {nice} | "
                         "{state} | {exit} | {runtime} |".format(**j))
        lines.append("")
        lines.append("  Logs in `logs/` (`build.<id>.log`, `build.meta.txt`, "
                     "`cell-1t.<id>.log`, `test-only.log`); raw results in "
                     "`results/cells-t1-<cell id>/`; scripts in `scripts/`.")
    else:
        lines.append("- **Class A Slurm jobs on evo2:** see `jobs.tsv` (job ids, time limits, "
                     "nice 13000 for the 30 min build and nice 11500 for the 15 min cell job; "
                     "the cell job depends on `afterok:<build>`).")
    lines.append("- **Launches (AB pairing):** 5 launches per arm per cell; BEFORE and AFTER are "
                 "paired in the same job, alternating in 5 rounds (`A B A B A B A B A B`, meta "
                 "`order=AB-1` for BEFORE and `AB-2` for AFTER; A=BEFORE, B=AFTER).")
    lines.append(f"- **Pin:** 1T `taskset -c {measured_cpus}`; **plain environment:** the six "
                 "thread-limit variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, "
                 "`MKL_NUM_THREADS`, `BLIS_NUM_THREADS`, `RAYON_NUM_THREADS`, "
                 "`NUMEXPR_NUM_THREADS`) unset.")
    lines.append("- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`, "
                 "`BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.")
    lines.append("- **Work folder:** `~/work/p454.3b-3541-d9e97e48` on evo2. Scripts start with "
                 "`cd \"$SLURM_SUBMIT_DIR\"` and were submitted from the work folder; results and "
                 "logs copied into this probe directory.")
    lines.append("")
    lines.append("## Outcome")
    lines.append("")
    if target_rows:
        gate_rows = [r for r in table_out if r["role"] == "gate"]
        per_arm = len(target_rows) // max(1, 2 * len(table_out))
        lines.append(f"- Harvested {len(target_rows)} rows from {len(table_out)} cells "
                     f"({per_arm} launches per arm per cell).")
        lines.append("- Gate rows (60 ns limit): " + ", ".join(
            f"{r['op']} {r['case']} {r['before_PASS_FAIL_INVALID']}→{r['after_PASS_FAIL_INVALID']}"
            for r in gate_rows) + " (BEFORE→AFTER PASS/FAIL/INVALID).")
    focus = [r for r in table_out if r["suite"] in ("softmax", "contraction")]
    if focus:
        lines.append("- **Focus — Softmax and MatMul 2x2 (the regressed rows):**")
        for r in focus:
            lines.append(f"  - {r['op']} {r['case']}: whole call BEFORE "
                         f"{r['before_whole_ours_bare_ns']} ns → AFTER "
                         f"{r['after_whole_ours_bare_ns']} ns ({r['whole_delta_pct']} %, ratio "
                         f"{r['ratio_after_over_before']}); call minus kernel BEFORE "
                         f"{r['before_call_minus_kernel_ns']} ns → AFTER "
                         f"{r['after_call_minus_kernel_ns']} ns "
                         f"({r['call_minus_kernel_delta_pct']} %, ratio "
                         f"{r['call_minus_kernel_ratio']}).")
    lines.append("- Whole-call delta (`whole_delta_pct`, AFTER vs BEFORE `ours_median_ns`): " +
                 "; ".join(f"{r['op']} {r['case']} {r['whole_delta_pct']} %"
                           for r in table_out) + ".")
    lines.append("- Call-minus-kernel delta: " +
                 "; ".join(f"{r['op']} {r['case']} {r['call_minus_kernel_delta_pct']} %"
                           for r in table_out) + ".")
    lines.append("")
    lines.append("## Per-op summary (BEFORE → AFTER, two columns)")
    lines.append("")
    lines.append("| op | row | n | role | whole call BEFORE ours/bare ns | whole call AFTER "
                 "ours/bare ns | whole ratio | whole delta % | call-minus-kernel BEFORE ns | "
                 "call-minus-kernel AFTER ns | cmk ratio | cmk delta % |")
    lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rec in table_out:
        lines.append(
            f"| {rec['op']} | {rec['case']} | {rec['n']} | {rec['role']} | "
            f"{rec['before_whole_ours_bare_ns']} | {rec['after_whole_ours_bare_ns']} | "
            f"{rec['ratio_after_over_before']} | {rec['whole_delta_pct']} | "
            f"{rec['before_call_minus_kernel_ns']} | {rec['after_call_minus_kernel_ns']} | "
            f"{rec['call_minus_kernel_ratio']} | {rec['call_minus_kernel_delta_pct']} |")
    lines.append("")
    lines.append("## Full table (all harvested columns)")
    lines.append("")
    hdr = ["suite", "op", "case", "n", "role", "nproc",
           "before_whole_ours_bare_ns", "after_whole_ours_bare_ns",
           "ratio_after_over_before", "whole_delta_pct",
           "before_call_minus_kernel_ns", "after_call_minus_kernel_ns",
           "call_minus_kernel_ratio", "call_minus_kernel_delta_pct",
           "before_diff_med_ns", "after_diff_med_ns", "diff_delta_pct",
           "before_PASS_FAIL_INVALID", "after_PASS_FAIL_INVALID",
           "mhz_before_med_p5_p95", "mhz_after_med_p5_p95",
           "slow_gt1_whole", "slow_gt3_whole",
           "slow_gt1_call_minus_kernel", "slow_gt3_call_minus_kernel"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("| " + " | ".join(["---"] * len(hdr)) + " |")
    for rec in table_out:
        lines.append("| " + " | ".join(str(rec.get(c, "")) for c in hdr) + " |")
    lines.append("")
    text = "\n".join(lines) + "\n"
    (D / "table.md").write_text(text)
    (D / "README.md").write_text(text)
    print(text)
    print(f"harvested {len(target_rows)} rows from {len(table_out)} cells")


if __name__ == "__main__":
    main()
