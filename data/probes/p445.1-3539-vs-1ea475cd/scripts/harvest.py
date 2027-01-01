#!/usr/bin/env python3
"""Harvest p445.1 vs-1ea475cd evo2 rows for tenferro-rs#3539.

Reads results/cells-t<1|4>-<job>/{before,after}/launch-*-<suite>/rows.tsv,
writes rows.tsv, rows.csv, summary-arms.tsv, table.tsv, table.csv, table.md, README.md.

BEFORE (T14 gate head): 1ea475cd3ca248c08965080c89bb9b59553df6fe with the five
expanded gate example harnesses overlaid from 681245b31c50cc5761f05fabbcbd94d9e6035ff0.
AFTER  (pr_head): 681245b31c50cc5761f05fabbcbd94d9e6035ff0.
"""
import argparse
import csv
import pathlib
import re
import statistics

BEFORE = "1ea475cd3ca248c08965080c89bb9b59553df6fe"
AFTER = "681245b31c50cc5761f05fabbcbd94d9e6035ff0"
SUITE_ORDER = {"reduce": 0, "indexing": 1, "structural": 2, "softmax": 3, "norm": 4}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "BLIS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS")
HOME_PREFIX = "/" + "home/"
HOME_RE = re.compile(re.escape(HOME_PREFIX) + r"[^/\s]+/")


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


def load_rows(D, include_rehearsal=False):
    rows = []
    for p in sorted(D.glob("results/cells-t*/**/launch-*/rows.tsv")):
        cell_name = p.parents[2].name
        if not include_rehearsal and "rehearsal" in cell_name:
            continue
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
                row["command"] = sanitize(meta.get("command", row.get("command", "")))
                row["binary_sha256"] = meta.get("binary_sha256", row.get("binary_sha256", ""))
                for k in THREAD_VARS:
                    row[k] = meta.get(k, row.get(k, "UNSET"))
                rows.append(row)
    for r in rows:
        r["side_label"] = "BEFORE" if r.get("side") == "before" else "AFTER"
        r["revision"] = BEFORE if r.get("side") == "before" else AFTER
        r["revision_role"] = "t14_gate_head" if r.get("side") == "before" else "pr_head"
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
        b_diff, a_diff = fnum(b, "diff_median_ns_median"), fnum(af, "diff_median_ns_median")
        b_bare, a_bare = fnum(b, "bare_median_ns_median"), fnum(af, "bare_median_ns_median")
        ours_d = pct(a_ours, b_ours)
        diff_d = pct(a_diff, b_diff)
        is_gate = any(r.get("limit_ns") for r in g["BEFORE"] + g["AFTER"])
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
        })

    with (D / "summary-arms.tsv").open("w", newline="") as fh:
        fh.write("\t".join(arms_cols) + "\n")
        for rec in arms_out:
            fh.write("\t".join(str(rec.get(c, "")) for c in arms_cols) + "\n")

    def _bucket(r):
        try:
            v = float(r.get("ours_delta_pct", ""))
        except (TypeError, ValueError):
            return (2, 1e9)
        if v > 3.0:
            return (0, -v)
        if v > 1.0:
            return (1, -v)
        return (2, -v)

    table_out.sort(key=lambda r: (0 if r["thread_job"] == "t1" else 1,) + _bucket(r))

    table_cols = list(table_out[0].keys()) if table_out else []
    write_rows(table_out, table_cols, "table", D)

    README_HEADER = '# p445.1 vs 1ea475cd — tenferro-rs#3539 at 681245b3 against the T14 gate head 1ea475cd\n\nQuiet-host evo2 comparison of `tensor4all/tenferro-rs` PR #3539 head\n`681245b31c50cc5761f05fabbcbd94d9e6035ff0` (AFTER) against the T14 gate head\n`1ea475cd3ca248c08965080c89bb9b59553df6fe` (BEFORE), covering the five repaired\nstage-2 ops (Reduce, Slice, Reshape, Softmax, Norm). Requested by the owner\'s\n2027-01-02 item 2.\n\n## Revisions and overlay\n\n- **BEFORE (T14 gate head):** `1ea475cd3ca248c08965080c89bb9b59553df6fe`\n  (production code entirely this commit), with the five expanded gate example\n  sources overlaid from `681245b31c50cc5761f05fabbcbd94d9e6035ff0` so the\n  harness is identical in both arms (same approach as p445.1\'s BEFORE):\n  `crates/tenferro-ops/examples/{reduce,indexing,structural,softmax,norm}_cpu_overhead_gate.rs`.\n  The BEFORE tree is a `git archive` of `1ea475cd...` from the evo2 tenferro-rs\n  checkout with those five files copied from the AFTER tree; its SHA-256\n  manifest and the five example hashes are verified by every build/cell job.\n- **AFTER (pr_head):** `681245b31c50cc5761f05fabbcbd94d9e6035ff0`\n  (tenferro-rs#3539 head; same tree as p445.1\'s AFTER).\n- **Overlay ids:** example sources from `681245b31c50cc5761f05fabbcbd94d9e6035ff0`\n  (identical to `a0ddf738609b832a1e0f0ad58bfdaf7691fd14e0`, the harness revision\n  of the PR body\'s local table).\n\nExample SHA-256 (identical both arms):\n- reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`\n- indexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`\n- structural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`\n- softmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`\n- norm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`\n\n## Binaries and harnesses\n\nRelease build, default features, baseline target features, built with\n`rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`,\n`-j4`, 4 CPUs, 30 min, nice 16000 (`logs/build-before.meta.txt`,\n`logs/build-after.meta.txt`; SHA-256 verified before every launch):\n\n| suite | BEFORE binary sha256 | AFTER binary sha256 |\n| --- | --- | --- |\n| reduce | `c14f722ac7f37fa67ba6b8186813aa20a834bb002f684877ca51bdcbd2f59708` | `18e26be0cd8a60d97a744e55f59cb6a0bdacaf0c682e6b976976f0e986b4572d` |\n| indexing | `29058115b18ecdaabac60f672ecc42139612d0d35d14028caa773d0dd9224876` | `d47261c9daf31f3a85e6ba8ff34b365f48bc5cd73c40c468e068202f22f2f1ef` |\n| structural | `aac6adc0ddce7fcf582b0ff4c7ba39ca8e70c1000c12ec5889590ddc2bcc1eb3` | `9ee1c0740e03056f3549d98163cb872c02b57694c0e673292b32ab329d0eb5d3` |\n| softmax | `483585288d50cf9ecd1bf48a8d22324ec3454708203dc71b3b84c264a2625328` | `ae2e985990267bcb6392472a61a442f04d0a3a6b3762a0c47a88cd28c4756732` |\n| norm | `b58fdc4837543e5a4afcc3479367d5ebfbb29b257201e84f5928c1fb8eac4a75` | `2ea7e5d36bbc7a34f2d89a095a0dfe49964893ad2fa0fcaa72196e4fa1f97642` |\n\n## Host and profile\n\n- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395), Slurm partition `perf`,\n  `--exclusive`, `nproc` 16, `nproc_all` 16, `Cpus_allowed_list` 0-15,\n  observer CPU 8.\n- **Fixed profile:** governor `performance`, boost `0`,\n  `scaling_max_freq=3000000` (3.0 GHz cap), verified before/after every launch.\n- **MHz per row:** 1 ms `scaling_cur_freq` sampler on observer CPU 8; table\n  columns give median/p5/p95 of the row windows.\n  - 1T: medians 2972.5–2987.2 MHz (BEFORE), 2972.7–2986.8 MHz (AFTER);\n    p5 min 2965.2 (BEFORE) / 2967.1 (AFTER); p95 max 2988.5 / 2988.9.\n  - 4T: medians 2000.0–2980.7 MHz (BEFORE), 2000.0–2988.9 MHz (AFTER);\n    142/165 BEFORE and 149/165 AFTER rows have a 2000.0 MHz median (minimum\n    cpufreq); p95 max 2984.8 / 2988.9. 4T is secondary.\n\n## Cells (33 per launch)\n\nThe p445.1 33-cell list restricted to the five lengths 4, 64, 1024, 16384,\n262144, keeping the strided/masked cells at n=64:\n\n- Reduce: `sum` n=4, 64, 1024, 16384, 262144; `sum_keepdims` n=4, 1024;\n  `sum_strided` n=64 (stride 2).\n- Slice: `slice_step2` n=4, 64, 1024, 16384, 262144; `slice_strided_in` n=64.\n- Reshape: `reshape` n=4, 64, 1024, 16384, 262144; `reshape_strided_in` n=64.\n- Softmax: `softmax` n=4, 64, 1024, 16384, 262144; `softmax_strided_in` n=64;\n  `softmax_masked` n=64.\n- Norm: `layer_norm` n=4, 64, 1024, 16384, 262144; `layer_norm_strided_in` n=64.\n\nGate rows: n=4 of the five main cases (limit 60 ns); the other 28 rows are\nreport-only.\n\n## Protocol\n\n- **Launches:** 5 launches per arm per cell, 5 rounds of (before, after)\n  alternating (`A B A B A B A B A B`, order `AB-1`/`AB-2`, 10 launches per\n  suite, 5 per arm), all five suites in every launch (660 raw rows: 2 jobs ×\n  2 arms × 5 launches × 33 cells).\n- **Pins:** 1T `taskset -c 0` (job `10897`); 4T `taskset -c 0-3` (job `10898`,\n  `afterany:10897`). The five gate harnesses are single-threaded by design (one\n  process, one thread), so the 4T job differs only in the allowed CPU set.\n- **Plain environment:** the six thread-limit variables (`OMP_NUM_THREADS`,\n  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`,\n  `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS`) unset.\n- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,\n  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.\n- **Builds:** two Slurm jobs on evo2 (`-j4`, 4 CPUs, 30 min, nice 16000,\n  `CARGO_TARGET_DIR` inside the work folder, rustc 1.100.1).\n- **Slurm jobs (all COMPLETED, exit `0:0`, from `jobcomp.log`):**\n\n| job | name | dependency | state | exit | wall |\n| --- | --- | --- | --- | --- | --- |\n| 10893 | `A-p445.1-vs1ea-build-before` | - | COMPLETED | 0:0 | 00:07:34 (05:09:45–05:17:19) |\n| 10895 | `A-p445.1-vs1ea-build-after` | - | COMPLETED | 0:0 | 00:07:38 (05:17:20–05:24:58) |\n| 10897 | `A-p445.1-vs1ea-cell-1t` | `afterok:10893:10895` | COMPLETED | 0:0 | 00:02:56 (05:24:58–05:27:54) |\n| 10898 | `A-p445.1-vs1ea-cell-4t` | `afterok:10893:10895,afterany:10897` | COMPLETED | 0:0 | 00:02:55 (05:27:55–05:30:50) |\n\n  Builds: 4 CPUs, 30 min, nice 16000. Cells: 15 min, nice 14500. Logs in\n  `logs/` (`build-before.10893.log`, `build-after.10895.log`,\n  `cell-1t.10897.log`, `cell-4t.10898.log`, plus `*.meta.txt`); raw results in\n  `results/cells-t1-10897/` and `results/cells-t4-10898/`.\n- **Work folder:** `~/work/p445.1-3539-vs-1ea475cd` on evo2. Scripts start with\n  `cd "$SLURM_SUBMIT_DIR"` and were submitted from the work folder; results and\n  logs copied into this probe directory.\n\n## Gate rows and merge rule\n\n- **Gate rows (n=4, 60 ns limit):** all five gate rows are 0 PASS / 5 FAIL / 0\n  INVALID in both arms, both thread counts; all rows `valid=true` (AFTER median diffs\n  80.28–100.18 ns 1T and 81.30–97.73 ns 4T, all > 60 ns; same FAIL as p445.1,\n  with the path overhead sharply reduced).\n- **Rule:** no cell more than 3 % slower (AFTER/BEFORE `ours_median_ns`, i.e.\n  `ours_delta_pct`) for either thread count; cells over 1 % are listed first and\n  cells over 3 % would be a FAIL.\n- **1T (job 10897):** 0 cells over 3 %; 0 cells in 1–3 %. No cell has a positive\n  `ours_delta_pct`: the least negative (worst) is Softmax `softmax` n=262144\n  -0.14 %, then Norm `layer_norm` n=262144 -0.17 % and Softmax `softmax` n=16384\n  -0.53 %.\n- **4T (job 10898):** 0 cells over 3 %; 0 cells in 1–3 %. No cell has a positive\n  `ours_delta_pct`: the least negative (worst) is Softmax `softmax` n=262144\n  -0.16 %, then Norm `layer_norm` n=262144 -0.36 % and Norm `layer_norm` n=16384\n  -0.93 %.\n- **Diff-delta note:** `diff_delta_pct` compares AFTER/BEFORE `diff_median_ns`\n  (`ours - bare`) and is noisy for small diffs. The table flags >3 % on:\n  1T Norm `layer_norm` n=1024 +151.48 %, n=16384 +102.49 %, n=262144 +100.32 %\n  (BEFORE bare median was 1605.05 / 25695.95 / 410826.10 ns vs AFTER\n  1286.76 / 20214.35 / 322910.90 ns while ours moved only -5.47 / -0.92 /\n  -0.17 %), plus 1T Softmax `softmax` n=262144 +1.65 % (1–3 %); 4T Norm\n  `layer_norm` n=1024 +152.41 %, n=16384 +102.44 %, n=262144 +100.21 %, Softmax\n  `softmax` n=16384 +22.69 %, n=262144 +53.44 %. These are diff-delta flags due\n  to the BEFORE bare baseline, not `ours_delta_pct` regressions; no cell exceeds\n  3 % on `ours_delta_pct`.\n\n## Harvest\n\nFrom the probe directory once results are copied into `results/`:\n\n```sh\npython3 scripts/harvest.py .\n```\n\nReads `results/cells-t<1|4>-<job>/{before,after}/launch-*-<suite>/rows.tsv` and\nwrites `rows.tsv`, `rows.csv`, `summary-arms.tsv`, `table.tsv`, `table.csv`,\n`table.md` (README.md and table.md are identical). 660 raw rows harvested: 2\ncell jobs × 2 arms × 5 launches × 33 cells = 66 unique cells × 5 launches × 2\narms.\n\n## Status\n\nBuilds 10893/10895 and cell jobs 10897/10898 COMPLETED exit `0:0`; harvested\n(660 rows from 66 cells). Outcome: no cell above 1 % (and none above 3 %) on\n`ours_delta_pct` at either thread count; worst cells are Softmax `softmax`\nn=262144 (-0.14 % 1T, -0.16 % 4T). Gate rows remain 0/5/0 FAIL both arms.'

    lines = README_HEADER.splitlines() + [""]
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
               "slow_gt1_ours", "slow_gt3_ours", "slow_gt1_diff", "slow_gt3_diff"]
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
