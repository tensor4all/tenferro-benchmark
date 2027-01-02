#!/usr/bin/env python3
"""Harvest p454.3 evo2 rows for tenferro-rs#3541.

Reads results/cells-t1-<job>/{before,after}/launch-*-<suite>/rows.tsv and
selects the seven small-op rows of the seven-row CPU overhead table:
Reduce sum n=4, Reduce sum_keepdims n=4, Slice slice_step2 n=4,
Reshape reshape n=4, Softmax softmax n=4, Norm layer_norm n=4,
MatMul 2x2 bare=plan.

BEFORE: e28b504c99660ccd70c4de75fd2aa16b11958847 (PR #3541 base) with the six
        gate example sources overlaid from AFTER.
AFTER:  a8374462f3d2f3b5fc23e2e92a05c4bfcf06fa2d (PR #3541 head).
"""
import argparse
import csv
import pathlib
import re
import statistics

BEFORE = "e28b504c99660ccd70c4de75fd2aa16b11958847"
AFTER = "a8374462f3d2f3b5fc23e2e92a05c4bfcf06fa2d"
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "BLIS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS")
HOME_PREFIX = "/" + "home/"
HOME_RE = re.compile(re.escape(HOME_PREFIX) + r"[^/\s]+/")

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
                if not is_target(row):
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
        0 if r.get("side_label") == "BEFORE" else 1,
        r.get("cell_dir", ""),
        int(r.get("launch", "0") or 0),
        target_index(r),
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
    for r in rows:
        key = (r.get("suite", ""), r.get("op", ""), r.get("case", ""), r.get("n", ""), r.get("row", ""))
        groups.setdefault(key, {"BEFORE": [], "AFTER": []})
        side = r.get("side_label", "")
        if side in ("BEFORE", "AFTER"):
            groups[key][side].append(r)

    arms_cols = [
        "suite", "row", "arm", "n_launches",
        "ours_median_ns_median", "ours_median_ns_min", "ours_median_ns_max",
        "bare_median_ns_median", "bare_median_ns_min", "bare_median_ns_max",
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
        nproc = next((r.get("nproc") for r in g["BEFORE"] + g["AFTER"] if r.get("nproc")), "")
        ratio = (a_ours / b_ours) if (a_ours is not None and b_ours not in (None, 0)) else None
        table_out.append({
            "suite": suite, "op": op, "case": case, "n": n, "row": row_name,
            "role": "gate" if is_gate else "report",
            "nproc": nproc,
            "before_ours_med_ns": fmt(b_ours), "after_ours_med_ns": fmt(a_ours),
            "ratio_after_over_before": fmt(ratio, 3),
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

    table_cols = list(table_out[0].keys()) if table_out else []
    write_rows(table_out, table_cols, "table", D)

    README_HEADER = f"""# p454.3 — evo2 before/after rows for tenferro-rs#3541 (seven small ops)

Quiet-host evo2 comparison of `tensor4all/tenferro-rs` PR #3541 head
`{AFTER}` (AFTER) against PR #3541 base
`{BEFORE}` (BEFORE; squash of #3539), covering the seven small-op
rows of the seven-row CPU overhead table. Requested by the owner's 2027-01-02
item 2; submitted before the 424 rows.

## Revisions and overlay

- **BEFORE (pr_base):** `{BEFORE}` with the six gate example
  sources overlaid from AFTER so the harness is identical in both arms
  (`crates/tenferro-ops/examples/{{reduce,indexing,structural,softmax,norm,contraction}}_cpu_overhead_gate.rs`).
- **AFTER (pr_head):** `{AFTER}` (tenferro-rs#3541 head).
- **Example SHA-256 (identical both arms):**
  - reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`
  - indexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`
  - structural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`
  - softmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`
  - norm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`
  - contraction `6e2cfe151ad5d7fda6ad8f433aefcdaa4c53470e35b3ff7b5bf58087811cc52e`

## Binaries

Release build, default features, baseline target features, built with
`rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`,
`-j4`, 4 CPUs, 30 min, nice 23000 (`logs/build.meta.txt`; SHA-256 verified
before every launch):

| suite | BEFORE binary sha256 | AFTER binary sha256 |
| --- | --- | --- |
| reduce | `18e26be0cd8a60d97a744e55f59cb6a0bdacaf0c682e6b976976f0e986b4572d` | `16225dee9c68fc1dc4dfccc2466f8575396c1179ba4a8442f0ded2516ea3d2e4` |
| indexing | `d47261c9daf31f3a85e6ba8ff34b365f48bc5cd73c40c468e068202f22f2f1ef` | `9c9e9d2bb5426f45809493b5eb1526b7d62f33f09ec1a7bfb5465aa421c16b8f` |
| structural | `9ee1c0740e03056f3549d98163cb872c02b57694c0e673292b32ab329d0eb5d3` | `9de5d5652ecc0f511f8511f8a1ffbbf088040b1a80a81a4008a2e2fe8abc0fb1` |
| softmax | `ae2e985990267bcb6392472a61a442f04d0a3a6b3762a0c47a88cd28c4756732` | `5e31f0929faa864a6e92c78009bad21122de955d3c26e8a84fef47a5595b88be` |
| norm | `2ea7e5d36bbc7a34f2d89a095a0dfe49964893ad2fa0fcaa72196e4fa1f97642` | `6e96d71bd003835546707cfe59752998cebb0fa87e9dc403dd971ee2667cc7f9` |
| contraction | `b80bc959744b2a807ecc39ca912b9ac4c57ff987b9d0361cd5d2dde355e05071` | `df0b790a75578fc9376b3fddc8941163700337017a24cd15373b32297a7aaecb` |

## Host and profile

- **Host:** evo2 (`EVO-X2`, AMD Ryzen AI MAX+ 395), Slurm partition `perf`,
  `--exclusive`, `nproc` 16, `nproc_all` 16, `Cpus_allowed_list` 0-15,
  measured pin `taskset -c 0`, observer CPU 8. Every row records `nproc=16`
  in `meta.txt`; the table carries it in `nproc`.
- **Fixed power profile:** governor `performance`, boost `0`,
  `scaling_max_freq=3000000` (3.0 GHz cap), verified before/after every launch.
- **MHz per row:** 1 ms `scaling_cur_freq` sampler on observer CPU 8; table
  columns give median/p5/p95 of the row windows. Row medians range
  2978.8–2982.2 MHz (BEFORE) and 2979.2–2982.0 MHz (AFTER); p5 minima
  2960.3 / 2959.6 MHz; p95 maxima 2988.1 / 2987.6 MHz.

## Cells (7 rows per launch)

- Reduce: `sum` n=4 (gate, 60 ns limit), `sum_keepdims` n=4 (report).
- Slice: `slice_step2` n=4 (gate).
- Reshape: `reshape` n=4 (gate).
- Softmax: `softmax` n=4 (gate).
- Norm: `layer_norm` n=4 (gate).
- MatMul: `matmul 2x2 bare=plan` (gate).

All six suites run in every launch. Five launches per arm per cell: 70
harvested rows (7 cells × 5 launches × 2 arms).

## Protocol

- **Class B Slurm jobs on evo2 (both COMPLETED, exit `0:0`, from `jobcomp.log`):**

| job id | name | role | cpus | time limit | nice | state | exit | wall |
| --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| 11140 | `B-p454.3-build` | build both revisions | 4 | 00:30:00 | 23000 | COMPLETED | 0:0 | 00:15:53 (10:45:44–11:01:37) |
| 11141 | `B-p454.3-cell-1t` | cells, 5 rounds | 16 | 00:10:00 | 21000 | COMPLETED | 0:0 | 00:06:01 (11:01:37–11:07:38) |

  Job 11141 depended on `afterok:11140`. Logs in `logs/`
  (`build.11140.log`, `build.meta.txt`, `cell-1t.11141.log`, `test-only.log`);
  raw results in `results/cells-t1-11141/`; scripts in `scripts/`.
- **Launches (ABBA pairing):** 5 launches per arm per cell; BEFORE and AFTER
  are paired in the same job, alternating in 5 rounds (`A B A B A B A B A B`,
  meta `order=AB-1` for BEFORE and `AB-2` for AFTER; A=BEFORE, B=AFTER).
- **Pin:** 1T `taskset -c 0`; **plain environment:** the six thread-limit
  variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `BLIS_NUM_THREADS`, `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS`) unset.
- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,
  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.
- **Work folder:** `~/work/p454.3-3541-a8374462` on evo2. Scripts start with
  `cd "$SLURM_SUBMIT_DIR"` and were submitted from the work folder; results and
  logs copied into this probe directory.

## Outcome

- Build 11140 succeeded (both revisions, 12 binaries, SHA-256 verified) and
  cell job 11141 completed all 6 suites × 5 rounds × 2 arms (70 rows harvested
  from 7 cells).
- Gate rows (n=4, 60 ns limit): all 6 gate rows are 0 PASS / 5 FAIL / 0
  INVALID in both arms; all rows `valid=true`.
- On `ours_delta_pct` (AFTER vs BEFORE `ours_median_ns`): 2 cells are more
  than 3 % slower — Softmax `softmax` n=4 +24.55 % (ratio 1.246) and MatMul
  `matmul 2x2 bare=plan` +4.00 % (ratio 1.040); Reshape `reshape` n=4 is
  +1.87 % (ratio 1.019). The other four rows improve: Reduce `sum` -5.21 %
  (ratio 0.948), Reduce `sum_keepdims` -6.40 % (ratio 0.936), Slice
  `slice_step2` -12.68 % (ratio 0.873), Norm `layer_norm` -11.64 % (ratio
  0.884).
- `diff_delta_pct` (AFTER vs BEFORE `diff_median_ns` = ours - bare) flags
  >3 % on Reshape +3.97 %, Softmax +53.99 %, MatMul +13.64 %; the four
  improving rows are -13.11 %, -12.41 %, -25.75 % and -23.72 %.

## Per-op summary (BEFORE → AFTER, ratio, ABBA)

| op | row | n | role | BEFORE ns | AFTER ns | ratio (AFTER/BEFORE) | delta % | ABBA (launches/arm) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
"""
    for rec in table_out:
        README_HEADER += (f"| {rec['op']} | {rec['case']} | {rec['n']} | {rec['role']} | "
                          f"{rec['before_ours_med_ns']} | {rec['after_ours_med_ns']} | "
                          f"{rec['ratio_after_over_before']} | {rec['ours_delta_pct']} | 5 / 5 |\n")
    README_HEADER += """
## Full table (all harvested columns)

"""
    hdr = ["suite", "op", "case", "n", "role", "nproc",
           "before_ours_med_ns", "after_ours_med_ns", "ratio_after_over_before", "ours_delta_pct",
           "before_bare_med_ns", "after_bare_med_ns",
           "before_diff_med_ns", "after_diff_med_ns", "diff_delta_pct",
           "before_PASS_FAIL_INVALID", "after_PASS_FAIL_INVALID",
           "mhz_before_med_p5_p95", "mhz_after_med_p5_p95",
           "slow_gt1_ours", "slow_gt3_ours", "slow_gt1_diff", "slow_gt3_diff"]
    lines = README_HEADER.splitlines() + [
        "| " + " | ".join(hdr) + " |",
        "| " + " | ".join(["---"] * len(hdr)) + " |",
    ]
    for rec in table_out:
        lines.append("| " + " | ".join(str(rec.get(c, "")) for c in hdr) + " |")
    lines.append("")
    text = "\n".join(lines) + "\n"
    (D / "table.md").write_text(text)
    (D / "README.md").write_text(text)
    print(text)
    print(f"harvested {len(rows)} rows from {len(table_out)} cells")


if __name__ == "__main__":
    main()
