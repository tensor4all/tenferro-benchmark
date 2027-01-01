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
                    rec[dst] = fmt(statistics.median(vals), 1)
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

    # Bucket: >3 % (FAIL), 1-3 % (repeat), <1 %; order each thread job by bucket then ratio.
    for rec in table_out:
        v = rec.get("ours_delta_pct", "")
        try:
            fv = float(v)
        except (TypeError, ValueError):
            fv = None
        if fv is None:
            rec["slow_bucket"] = ""
            rec["_bucket"] = 2
        elif fv > 3.0:
            rec["slow_bucket"] = ">3%"
            rec["_bucket"] = 0
        elif fv > 1.0:
            rec["slow_bucket"] = "1-3%"
            rec["_bucket"] = 1
        else:
            rec["slow_bucket"] = "<1%"
            rec["_bucket"] = 2
    table_out.sort(key=lambda r: (
        0 if r["thread_job"] == "t1" else 1,
        r["_bucket"],
        -(float(r["ours_delta_pct"]) if r.get("ours_delta_pct") not in ("", None) else -1e9),
    ))

    table_cols = [c for c in (list(table_out[0].keys()) if table_out else []) if c != "_bucket"]
    write_rows(table_out, table_cols, "table", D)

    def get_table():
        return [{k: v for k, v in r.items() if k != "_bucket"} for r in table_out]

    trows = get_table()
    bmeta = read_meta(D / "logs/build-before.meta.txt")
    ameta = read_meta(D / "logs/build-after.meta.txt")
    suites = ["reduce", "indexing", "structural", "softmax", "norm"]
    op_of = {"reduce": "Reduce", "indexing": "Slice", "structural": "Reshape",
             "softmax": "Softmax", "norm": "Norm"}

    def pct_of(r):
        try:
            return float(r["ours_delta_pct"])
        except (TypeError, ValueError):
            return None

    over3 = [r for r in trows if pct_of(r) is not None and pct_of(r) > 3.0]
    mid = [r for r in trows if pct_of(r) is not None and 1.0 < pct_of(r) <= 3.0]
    worst = max((r for r in trows if pct_of(r) is not None), key=pct_of, default=None)
    gate_rows = [r for r in trows if r["role"] == "gate"]

    lines = []
    lines.append("# p445.1 — evo2 before/after rows for tenferro-rs#3539 (T14b, five stage-2 ops)")
    lines.append("")
    lines.append("Quiet-host evo2 before/after timing rows for `tensor4all/tenferro-rs` PR #3539")
    lines.append("(branch `redesign/one-route`, T14b: Reduce, Slice, Reshape, Softmax, Norm CPU")
    lines.append("dispatch overhead), requested by the owner's merge condition.")
    lines.append("")
    lines.append("## Revisions")
    lines.append("")
    lines.append(f"- **BEFORE (pr_base):** `{BEFORE}` — production code is entirely this base")
    lines.append("  commit; the five expanded gate harness examples are overlaid from")
    lines.append(f"  `{AFTER}` (identical to")
    lines.append("  `a0ddf738609b832a1e0f0ad58bfdaf7691fd14e0`, the harness revision of the PR")
    lines.append("  body's local table), because the base tree still has the pre-expansion")
    lines.append("  harnesses without the 16384/262144/strided/masked cells. The before/after")
    lines.append("  trees are `git archive <rev>` extractions (BEFORE with the five example files")
    lines.append("  overlaid); each job verifies a SHA-256 manifest of its tree plus the five")
    lines.append("  example hashes.")
    lines.append(f"- **AFTER (pr_head):** `{AFTER}` — PR head.")
    lines.append("")
    lines.append("## Binaries and harnesses")
    lines.append("")
    lines.append("Example SHA-256 (identical BEFORE/AFTER, overlaid for BEFORE):")
    for s_ in suites:
        sha = bmeta.get(f"{s_}_example_sha256", ameta.get(f"{s_}_example_sha256", ""))
        lines.append(f"- {s_} `{sha}`")
    lines.append("")
    lines.append("Binary SHA-256 (release build, default features, baseline target features):")
    lines.append("")
    lines.append("| suite | BEFORE binary sha256 | AFTER binary sha256 |")
    lines.append("| --- | --- | --- |")
    for s_ in suites:
        lines.append(f"| {s_} | `{bmeta.get(f'{s_}_binary_sha256','')}` | `{ameta.get(f'{s_}_binary_sha256','')}` |")
    lines.append("")
    lines.append(f"Built in jobs 10877 (BEFORE) / 10878 (AFTER) with `{bmeta.get('rustc','').rstrip(';')}`, "
                 f"`{bmeta.get('cargo','')}`; `-j4`, 4 CPUs, 30 min, nice 13000. "
                 "`logs/build-before.10872.log` and `logs/build-after.10873.log` are failed early attempts "
                 "before the trees were git archives (no Slurm job entry); 10877/10878 succeeded.")
    lines.append("")
    lines.append("## Host and profile")
    lines.append("")
    lines.append("- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395), Slurm partition `perf`, `--exclusive`,")
    lines.append("  `nproc` 16, `nproc_all` 16, `Cpus_allowed_list` 0-15, observer CPU 8.")
    lines.append("- **Fixed profile:** governor `performance`, boost `0`, `scaling_max_freq=3000000`")
    lines.append("  (3.0 GHz cap), verified before/after every launch.")
    lines.append("- **MHz per row:** 1 ms `scaling_cur_freq` sampler on the observer CPU; table columns")
    lines.append("  give median/p5/p95 of the row windows. 1T medians 2972.7–2984.4 MHz (p5 min")
    lines.append("  2964.4, p95 max 2989.0). 4T sampled 2000.0 MHz (minimum cpufreq) on many rows")
    lines.append("  (24/33 AFTER and 31/33 BEFORE rows have a 2000.0 MHz median); 4T wall times match")
    lines.append("  1T within ~1% and 4T is secondary.")
    lines.append("")
    lines.append("## Protocol")
    lines.append("")
    lines.append("- **Jobs:** build-before `10877` (4 CPUs, 30 min, nice 13000, `-j4`), build-after")
    lines.append("  `10878` (same); cell 1T `10879` (`afterok:10877:10878`, 15 min, nice 11500,")
    lines.append("  pin `taskset -c 0`); cell 4T `10880` (`afterok:10877:10878,afterany:10879`,")
    lines.append("  15 min, nice 11500, pin `taskset -c 0-3`). All COMPLETED, exit `0:0`")
    lines.append("  (`jobcomp.log`). Work folder on evo2: `~/work/p445.1-3539-681245b3`.")
    lines.append("- **Pins:** 1T `taskset -c 0` (job 10879), 4T `taskset -c 0-3` (job 10880). The five")
    lines.append("  gate harnesses are single-threaded by design (one process, one thread), so the 4T")
    lines.append("  job differs only in the allowed CPU set; 4T is secondary.")
    lines.append("- **Plain environment:** `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,")
    lines.append("  `BLIS_NUM_THREADS`, `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS` all UNSET (recorded")
    lines.append("  per launch).")
    lines.append("- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,")
    lines.append("  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.")
    lines.append("- **ABBA:** 3 rounds = 6 launches per arm per suite per cell (`before/after/after/before`")
    lines.append("  repeated 3 times); all five suites in each cell job.")
    lines.append("- **Per row:** median of 30 paired per-call block differences (`ours - bare`); A/A")
    lines.append("  control `<= max(5 ns, 10% of bare median)`; INVALID is never PASS. Every launch")
    lines.append("  records host, nproc, Cpus_allowed_list, env SET/UNSET, exact command, binary")
    lines.append("  sha256 and Slurm job id; every row records MHz median/p5/p95.")
    lines.append("")
    lines.append("## Cells (33 per launch)")
    lines.append("")
    lines.append("- Reduce: `sum` n=4, 64, 1024, 16384, 262144; `sum_keepdims` n=4, 1024;")
    lines.append("  `sum_strided` n=64 (stride 2).")
    lines.append("- Slice: `slice_step2` n=4, 64, 1024, 16384, 262144; `slice_strided_in` n=64.")
    lines.append("- Reshape: `reshape` n=4, 64, 1024, 16384, 262144; `reshape_strided_in` n=64.")
    lines.append("- Softmax: `softmax` n=4, 64, 1024, 16384, 262144; `softmax_strided_in` n=64;")
    lines.append("  `softmax_masked` n=64.")
    lines.append("- Norm: `layer_norm` n=4, 64, 1024, 16384, 262144; `layer_norm_strided_in` n=64.")
    lines.append("")
    lines.append("33 cells total (8 Reduce + 6 Slice + 6 Reshape + 7 Softmax + 6 Norm). Gate rows:")
    lines.append("n=4 of the five main cases (Reduce `sum`, Slice `slice_step2`, Reshape `reshape`,")
    lines.append("Softmax `softmax`, Norm `layer_norm`), absolute limit 60 ns; the other 28 rows are")
    lines.append("report-only.")
    lines.append("")
    lines.append("## Gate rows and merge rule")
    lines.append("")
    lines.append("- **Gate rows (n=4, 60 ns limit):** all five are FAIL in 6/6 launches for both")
    lines.append("  BEFORE and AFTER (0 PASS / 6 FAIL / 0 INVALID per arm), all `valid=true`.")
    for r in gate_rows:
        lines.append(f"  - {r['op']} `{r['case']}` n=4 ({r['thread_job']}): diff "
                     f"{r['before_diff_med_ns']} -> {r['after_diff_med_ns']} ns "
                     f"(ours {r['before_ours_med_ns']} -> {r['after_ours_med_ns']} ns), "
                     f"gate {r['before_PASS_FAIL_INVALID']} -> {r['after_PASS_FAIL_INVALID']}.")
    lines.append("- **Rule:** no path more than 3 % slower (AFTER/BEFORE) for the merge; a cell")
    lines.append("  over 1 % is repeated with more rounds; a cell over 3 % stays a FAIL.")
    lines.append("- **Outcome:** 0 cells over 3 %; 1 cell over 1 % and under 3 % — Reshape")
    lines.append("  `reshape` n=262144, 1T +1.58 %, 4T +1.18 % (flagged for the follow-up repeat;")
    lines.append("  see `repeat/README.md`). All other cells are under 1 %.")
    lines.append("- **Follow-up repeat (jobs 10894/10896, 15 ABBA rounds):** Reshape `reshape`")
    lines.append("  n=262144 is 1T +1.50 % (50926.40 -> 51690.90 ns) and 4T -4.00 %")
    lines.append("  (55493.30 -> 53275.80 ns); still no cell over 3 %, and no new cell over 1 %.")
    lines.append("  Both jobs COMPLETED exit `0:0` (wall 00:17:25 / 00:17:27).")
    lines.append("")
    lines.append("## Path-count verification note (PR body)")
    lines.append("")
    lines.append("At `681245b31`, `cargo run --locked -p tenferro-ops --features path-counters")
    lines.append("--example ops_path_counts` passes all path-count and PlanCache assertions for the")
    lines.append("measured shapes and controls: the measured Reduce and Slice rows take the cached")
    lines.append("plan (e.g. `sum n=4`: 220/220 cached, 0 fallback; `slice_step2 n=4`: 220/220")
    lines.append("cached, 0 fallback), the measured Reshape, Softmax and Norm rows take the direct")
    lines.append("path (e.g. `reshape n=4`: 200/200 direct, 0 fallback; `softmax n=4`: 200/200")
    lines.append("direct; `layer_norm n=4`: 200/200 direct), and the negative controls take the")
    lines.append("fallback (strided n=64 for all five ops, `softmax n=64 (masked)`, `norm n=64")
    lines.append("(affine)`: 0 direct/cached, 100 fallback). The PR body's path-count section")
    lines.append("records the per-shape call counts.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    if worst is not None:
        lines.append(f"- Worst cell ratio (AFTER/BEFORE ours): {worst['op']} `{worst['case']}` "
                     f"n={worst['n']} at {worst['thread_job']}: {worst['ours_delta_pct']} % in the 6-launch cell jobs, 1.50 % in the 15-round repeat.")
    mid_desc = ", ".join(
        "%s %s n=%s %s %s%%" % (r["op"], r["case"], r["n"], r["thread_job"], r["ours_delta_pct"])
        for r in mid)
    over3_cells = len({(r["op"], r["case"], r["n"]) for r in over3})
    mid_cells = len({(r["op"], r["case"], r["n"]) for r in mid})
    lines.append(f"- Cells over 3 %: {over3_cells} ({len(over3)} rows). Cells 1–3 %: {mid_cells} "
                 f"(Reshape reshape n=262144: t1 1.58 % cell / 1.50 % repeat; t4 1.18 % cell, -4.00 % repeat).")
    lines.append("- Gate rows: 5 rows × 2 arms × 2 thread jobs × 6 launches = 120/120 FAIL "
                 "(0 PASS, 0 INVALID); all FAIL both BEFORE and AFTER. The repeat repeats this "
                 "with 30 launches per arm per thread (0 PASS / 30 FAIL / 0 INVALID on every gate row).")
    lines.append("")
    lines.append("## Harvest and tables")
    lines.append("")
    lines.append("`python3 scripts/harvest.py .` from this directory regenerates `rows.tsv`,")
    lines.append("`rows.csv`, `summary-arms.tsv`, `table.tsv`, `table.csv`, `table.md` and this")
    lines.append("`README.md` (README.md and table.md are identical). 792 raw rows harvested: 2 cell")
    lines.append("jobs × 2 arms × 6 launches × 33 cells = 66 unique cells × 6 launches × 2 arms.")
    lines.append("")
    lines.append("Primary metric: `ours_delta_pct` = AFTER/BEFORE `ours_median_ns` (raw path time).")
    lines.append("`diff_delta_pct` compares AFTER/BEFORE `diff_median_ns` (`ours - bare`) and is")
    lines.append("noisy for small diffs; gate PASS/FAIL is on the n=4 60 ns limit. Rows are ordered")
    lines.append("with cells over 3 % first, then 1–3 %, then under 1 % (descending ratio within")
    lines.append("each bucket).")
    lines.append("")
    hdr = ["suite", "op", "case", "n", "role", "slow_bucket",
           "before_ours_med_ns", "after_ours_med_ns", "ours_delta_pct",
           "before_bare_med_ns", "after_bare_med_ns",
           "before_diff_med_ns", "after_diff_med_ns", "diff_delta_pct",
           "before_PASS_FAIL_INVALID", "after_PASS_FAIL_INVALID",
           "mhz_before_med_p5_p95", "mhz_after_med_p5_p95", "note"]
    for tj, title in (("t1", "## t1 cell job (job 10879, taskset -c 0)"),
                      ("t4", "## t4 cell job (job 10880, taskset -c 0-3, secondary)")):
        sub = [r for r in trows if r["thread_job"] == tj]
        if not sub:
            continue
        lines.append(title)
        lines.append("")
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("| " + " | ".join(["---"] * len(hdr)) + " |")
        for rec in sub:
            lines.append("| " + " | ".join(str(rec.get(c, "")) for c in hdr) + " |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (D / "table.md").write_text(text)
    (D / "README.md").write_text(text)
    print(text)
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
