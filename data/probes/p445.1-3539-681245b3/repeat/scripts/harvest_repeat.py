#!/usr/bin/env python3
"""Harvest the p445.1 15-round repeat evo2 rows for tenferro-rs#3539.

Reads results/repeat-t<1|4>-<job>/{before,after}/launch-*-<suite>/rows.tsv and
writes repeat/{rows.tsv,rows.csv,summary-arms.tsv,table.tsv,table.csv,table.md,README.md}.

BEFORE (pr_base): 555aa459d1314bff57befeae1ac8eb0e66e7bb52 with the five
expanded gate example harnesses overlaid from 681245b31c50cc5761f05fabbcbd94d9e6035ff0.
AFTER  (pr_head): 681245b31c50cc5761f05fabbcbd94d9e6035ff0.
"""
import argparse
import csv
import pathlib
import re
import statistics

BEFORE = "555aa459d1314bff57befeae1ac8eb0e66e7bb52"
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
    for p in sorted(D.glob("results/repeat-t*/**/launch-*/rows.tsv")):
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
    ap.add_argument("dir", nargs="?", default=str(pathlib.Path(__file__).resolve().parent.parent.parent))
    ap.add_argument("--include-rehearsal", action="store_true")
    a = ap.parse_args()
    ROOT = pathlib.Path(a.dir)
    D = ROOT / "repeat"
    D.mkdir(parents=True, exist_ok=True)

    rows = load_rows(ROOT, a.include_rehearsal)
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

    README_HEADER = "# p445.1 repeat — 15 ABBA rounds for the Reshape `reshape` n=262144 cell\n\nRepeat of the single 1–3 % cell from p445.1 (`Reshape` `reshape` n=262144) with\nmore rounds, per the owner's rule that a cell over 1 % is repeated before the\ntable is final. Same probe binaries and trees as p445.1 (work folder\n`~/work/p445.1-3539-681245b3` on evo2).\n\n## Revisions and binaries\n\n- **BEFORE (pr_base):** `555aa459d1314bff57befeae1ac8eb0e66e7bb52` with the five\n  expanded gate example sources overlaid from\n  `681245b31c50cc5761f05fabbcbd94d9e6035ff0` (same as p445.1 BEFORE).\n- **AFTER (pr_head):** `681245b31c50cc5761f05fabbcbd94d9e6035ff0`.\n- **Binaries:** unchanged from p445.1, jobs 10877/10878 (sha256 verified before\n  every launch):\n\n| suite | BEFORE binary sha256 | AFTER binary sha256 |\n| --- | --- | --- |\n| reduce | `62c09b0e31182bb6e1721ea009891be8ba3d3cd233409e09e8f0d6aa260527da` | `18e26be0cd8a60d97a744e55f59cb6a0bdacaf0c682e6b976976f0e986b4572d` |\n| indexing | `36b0aeef597cdaf9126359fd8d3f562b5ffdd8d6aac039770fb04e7bdb63ab8e` | `d47261c9daf31f3a85e6ba8ff34b365f48bc5cd73c40c468e068202f22f2f1ef` |\n| structural | `c6b652fc4bc2552f2e98f344a9a6365fe133798f2747568eea65f7f3fefee017` | `9ee1c0740e03056f3549d98163cb872c02b57694c0e673292b32ab329d0eb5d3` |\n| softmax | `4156bdbb99f06ea4e63550fde394ff92516f4871efef98ef83072313a9569393` | `ae2e985990267bcb6392472a61a442f04d0a3a6b3762a0c47a88cd28c4756732` |\n| norm | `f8d09e28ee34e7b257b4583c71f91b0e3b0d62df6176f811ddfbaf4051570f1e` | `2ea7e5d36bbc7a34f2d89a095a0dfe49964893ad2fa0fcaa72196e4fa1f97642` |\n\nExample SHA-256 (identical both arms): reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`,\nindexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`,\nstructural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`,\nsoftmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`,\nnorm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`.\n\n## Host and profile\n\n- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395), Slurm partition `perf`,\n  `--exclusive`, `nproc` 16, `nproc_all` 16, `Cpus_allowed_list` 0-15,\n  observer CPU 8.\n- **Fixed profile:** governor `performance`, boost `0`,\n  `scaling_max_freq=3000000` (3.0 GHz cap), verified before/after every launch.\n- **MHz per row:** 1 ms `scaling_cur_freq` sampler on observer CPU 8; table\n  columns give median/p5/p95 of the row windows.\n  - 1T: medians 2972.2–2983.0 MHz (BEFORE), 2970.3–2984.0 MHz (AFTER);\n    p5 min 2964.4 (BEFORE) / 2957.3 (AFTER); p95 max 2986.0 / 2986.1.\n  - 4T: medians 2000.0–2991.5 MHz (BEFORE), 2000.0–2990.5 MHz (AFTER);\n    896/990 BEFORE and 815/990 AFTER rows have a 2000.0 MHz median (minimum\n    cpufreq); p95 max 2993.1 / 2991.8. 4T is secondary.\n\n## Protocol\n\n- **Rounds:** 15 ABBA rounds per thread count = 60 launches per thread count,\n  30 launches per arm (all five suites in every launch, 33 cells; 990 rows per\n  arm per thread).\n- **Pins:** 1T `taskset -c 0` (job `10894`), 4T `taskset -c 0-3` (job `10896`,\n  `afterany:10894`).\n- **Host / profile:** `EVO-X2`, partition `perf`, `--exclusive`, fixed profile\n  (governor `performance`, boost `0`, `scaling_max_freq=3000000`), verified\n  before/after every launch; 1 ms `scaling_cur_freq` sampler on observer CPU 8.\n- **Plain environment:** the six thread-limit variables (`OMP_NUM_THREADS`,\n  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`,\n  `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS`) unset.\n- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,\n  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.\n- **Slurm jobs (all COMPLETED, exit `0:0`, from `jobcomp.log`):**\n\n| job | name | dependency | state | exit | wall |\n| --- | --- | --- | --- | --- | --- |\n| 10894 | `A-p445.1-repeat-1t` | - | COMPLETED | 0:0 | 00:17:25 (02:34:39–02:52:04) |\n| 10896 | `A-p445.1-repeat-4t` | `afterany:10894` | COMPLETED | 0:0 | 00:17:27 (04:52:18–05:09:45) |\n\n  Both 20 min limit, nice 15000, submitted from the work folder on evo2; scripts\n  under `repeat/scripts/`. Logs: `../logs/repeat-1t.10894.log`,\n  `../logs/repeat-4t.10896.log`; raw results:\n  `../results/repeat-t1-10894/`, `../results/repeat-t4-10896/`.\n- **Results:** `~/work/p445.1-3539-681245b3/results/repeat-t<1|4>-<job>/` on\n  evo2, copied into this probe's `results/`.\n\n## Gate rule and outcome\n\n- **Rule:** no cell more than 3 % slower (AFTER/BEFORE `ours_median_ns`, i.e.\n  `ours_delta_pct`) for either thread count; cells over 1 % are listed first and\n  cells over 3 % would be a FAIL.\n- **Gate rows (n=4, 60 ns limit):** all five gate rows are 0 PASS / 30 FAIL / 0\n  INVALID in both arms, both thread counts; all rows `valid=true`.\n- **1T (job 10894):** 0 cells over 3 %; 1 cell in 1–3 % — Reshape `reshape`\n  n=262144, +1.50 % (50926.40 -> 51690.90 ns). All other 32 cells are negative\n  (least negative: Norm `layer_norm` n=262144 -0.05 %).\n- **4T (job 10896):** 0 cells over 3 %; 0 cells in 1–3 %. Reshape `reshape`\n  n=262144 is -4.00 % (55493.30 -> 53275.80 ns); worst other cell is Norm\n  `layer_norm` n=262144 +0.05 %.\n- **Diff-delta note:** `diff_delta_pct` compares AFTER/BEFORE `diff_median_ns`\n  (`ours - bare`) and is noisy for small diffs; the table flags 1T Reshape\n  `reshape` n=262144 +134.45 % (diff -796.95 -> 274.55 ns on ~52 us bare),\n  Softmax `softmax` n=16384 +64.38 %, n=262144 +39.03 %, and 4T Softmax\n  `softmax` n=16384 +39.48 %, n=262144 +32.26 %, Norm `layer_norm` n=262144\n  +154.77 % (diff 165.05 -> 420.50 ns on ~322 us bare). These are diff-delta\n  flags, not `ours_delta_pct` regressions; no cell exceeds 3 % on `ours_delta_pct`.\n\n## Harvest\n\nFrom the probe root (`~/work/p445.1-3539-681245b3` on evo2, or this probe\ndirectory once the results are copied into `results/`):\n\n```sh\npython3 repeat/scripts/harvest_repeat.py .\n```\n\nReads `results/repeat-t<1|4>-*/{before,after}/launch-*-<suite>/rows.tsv` and\nwrites `repeat/rows.tsv`, `repeat/rows.csv`, `repeat/summary-arms.tsv`,\n`repeat/table.tsv`, `repeat/table.csv`, `repeat/table.md` (README.md and\ntable.md are identical). 3960 raw rows harvested: 2 jobs × 2 arms × 30 launches\n× 33 cells = 66 unique cells × 30 launches × 2 arms.\n\n## Status\n\nBoth repeat jobs COMPLETED exit `0:0`; harvested (3960 rows from 66 cells).\nOutcome: Reshape `reshape` n=262144 remains 1T +1.50 % (1–3 %, not >3 %) and\n4T -4.00 %; no cell above 3 % in either thread count."

    lines = README_HEADER.splitlines() + [""]
    for tj in ("t1", "t4"):
        sub = [r for r in table_out if r["thread_job"] == tj]
        if not sub:
            continue
        lines.append(f"## {tj} repeat cell job")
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
