"""analyze.py <campaign_dir>: combine results/*/rows.tsv into rows.{tsv,csv} and
comparison.{tsv,csv} (before/after median per case across the alternating rounds,
with per-round values and spread).
"""
import csv
import math
import pathlib
import statistics
import sys

root = pathlib.Path(sys.argv[1])
results_dir = root / "results"
header = [
    "revision",
    "harness_revision",
    "side",
    "round",
    "threads",
    "id",
    "median_ns",
    "iqr_ns",
    "mhz_median",
    "mhz_min",
    "freq_samples",
    "host",
    "nproc",
    "nproc_all",
    "governor",
    "boost",
    "job",
]


def write_table(stem: pathlib.Path, hdr: list[str], rows: list[list[str]]) -> None:
    with stem.with_suffix(".tsv").open("w", newline="") as fh:
        fh.write("\t".join(hdr) + "\n")
        for r in rows:
            fh.write("\t".join(r) + "\n")
    with stem.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)


combined: list[list[str]] = []
cells: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
for path in sorted(results_dir.glob("*/rows.tsv")):
    with path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            combined.append([r.get(h, "") for h in header])
            case = r["id"].split("/", 2)[2]
            cells.setdefault((r["side"], r["round"]), {})[case] = r
combined.sort(key=lambda r: (r[2], r[3], r[5]))
if combined:
    write_table(root / "rows", header, combined)
    print(f"rows={len(combined)}")

rounds = sorted({rnd for _, rnd in cells}, key=lambda x: int(x.lstrip("r")))
cases = sorted({c for key in cells for c in cells[key]})
if not cases or not rounds:
    sys.exit("no results")

first = next(iter(cells.values()))
sample_row = next(iter(first.values()))

cmp_header = [
    "revision_after",
    "revision_before",
    "harness_revision",
    "threads",
    "case",
]
cmp_header += [f"before_{rnd}_ns" for rnd in rounds]
cmp_header += [f"after_{rnd}_ns" for rnd in rounds]
cmp_header += [
    "before_median_ns",
    "after_median_ns",
    "after_over_before",
    "before_min_ns",
    "before_max_ns",
    "before_spread_pct",
    "after_min_ns",
    "after_max_ns",
    "after_spread_pct",
]
cmp_header += [f"ratio_{rnd}" for rnd in rounds]
cmp_header += [
    "ratio_min",
    "ratio_max",
    "host",
    "nproc",
    "nproc_all",
    "governor",
    "boost",
    "before_jobs",
    "after_jobs",
]

cmp_rows = []
ratios = []
for case in cases:
    bs = [cells.get(("before", rnd), {}).get(case) for rnd in rounds]
    as_ = [cells.get(("after", rnd), {}).get(case) for rnd in rounds]
    if not all(bs) or not all(as_):
        print(f"WARN incomplete case {case}", file=sys.stderr)
        continue
    bvals = [float(x["median_ns"]) for x in bs]
    avals = [float(x["median_ns"]) for x in as_]
    bm = statistics.median(bvals)
    am = statistics.median(avals)
    ratio = am / bm
    rvals = [a / b for a, b in zip(avals, bvals)]
    ratios.append((case, ratio, rvals))
    bmin, bmax = min(bvals), max(bvals)
    amin, amax = min(avals), max(avals)
    row = [
        as_[0]["revision"],
        bs[0]["revision"],
        as_[0]["harness_revision"],
        as_[0]["threads"],
        case,
    ]
    row += [f"{v:.1f}" for v in bvals]
    row += [f"{v:.1f}" for v in avals]
    row += [
        f"{bm:.1f}",
        f"{am:.1f}",
        f"{ratio:.4f}",
        f"{bmin:.1f}",
        f"{bmax:.1f}",
        f"{(bmax - bmin) / bm * 100.0:.2f}",
        f"{amin:.1f}",
        f"{amax:.1f}",
        f"{(amax - amin) / am * 100.0:.2f}",
    ]
    row += [f"{r:.4f}" for r in rvals]
    row += [
        f"{min(rvals):.4f}",
        f"{max(rvals):.4f}",
        as_[0]["host"],
        as_[0]["nproc"],
        as_[0]["nproc_all"],
        as_[0]["governor"],
        as_[0]["boost"],
        ",".join(x["job"] for x in bs),
        ",".join(x["job"] for x in as_),
    ]
    cmp_rows.append(row)

if cmp_rows:
    write_table(root / "comparison", cmp_header, cmp_rows)
    print(f"comparison_cases={len(cmp_rows)}")

if ratios:
    rs = [r for _, r, _ in ratios]
    gm = math.exp(sum(math.log(x) for x in rs) / len(rs))
    med = statistics.median(rs)
    print(
        f"ALL n={len(rs)} geomean={gm:.4f} median={med:.4f} "
        f"min={min(rs):.4f} max={max(rs):.4f} >1.05={sum(1 for x in rs if x > 1.05)}"
    )
    for case, ratio, rvals in ratios:
        print(f"CASE {case} ratio={ratio:.4f} rounds={','.join(f'{x:.4f}' for x in rvals)}")
