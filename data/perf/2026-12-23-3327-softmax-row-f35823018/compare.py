"""compare.py <fix campaign dir> <main baseline dir>:
Pair fix-t{1,8} rows against main-t1-1553 and main-t8-1555 -> comparison.csv + comparison.tsv.

Ratios are fix / main of the per-case median.
"""
import csv
import math
import pathlib
import sys

fix_root = pathlib.Path(sys.argv[1])
main_root = pathlib.Path(sys.argv[2])

fix_cells = {}
for path in sorted(fix_root.glob("results/fix-t*-*/rows.tsv")):
    parts = path.parent.name.split("-")
    t = parts[1][1:]
    with path.open() as fh:
        fix_cells[t] = {
            r["id"].split("/", 2)[2]: r for r in csv.DictReader(fh, delimiter="\t")
        }

main_cells = {}
for t, job in (("1", "1553"), ("8", "1555")):
    path = main_root / "results" / f"main-t{t}-{job}" / "rows.tsv"
    with path.open() as fh:
        main_cells[t] = {
            r["id"].split("/", 2)[2]: r for r in csv.DictReader(fh, delimiter="\t")
        }

header = [
    "revision_fix",
    "revision_main",
    "threads",
    "case",
    "fix_median_ns",
    "fix_iqr_ns",
    "fix_mhz_median",
    "fix_host",
    "fix_nproc",
    "fix_job",
    "main_median_ns",
    "main_iqr_ns",
    "main_mhz_median",
    "main_host",
    "main_nproc",
    "main_job",
    "fix_over_main",
]
out_rows = []
for t in ("1", "8"):
    if t not in fix_cells:
        continue
    fix, main = fix_cells[t], main_cells[t]
    assert fix.keys() == main.keys(), f"case mismatch for t={t}"
    ratios = {}
    for case in sorted(fix):
        a, b = fix[case], main[case]
        ratio = float(a["median_ns"]) / float(b["median_ns"])
        ratios[case] = ratio
        out_rows.append(
            [
                a["revision"],
                b["revision"],
                t,
                case,
                a["median_ns"],
                a["iqr_ns"],
                f"{int(a['khz_median']) / 1000.0:.1f}",
                a["host"],
                a["nproc"],
                a["job"],
                b["median_ns"],
                b["iqr_ns"],
                f"{int(b['khz_median']) / 1000.0:.1f}",
                b["host"],
                b["nproc"],
                b["job"],
                f"{ratio:.4f}",
            ]
        )
    geo = math.exp(sum(map(math.log, ratios.values())) / len(ratios))
    above = {c: r for c, r in ratios.items() if r > 1.05}
    max_case, max_r = max(ratios.items(), key=lambda kv: kv[1])
    print(
        f"threads={t} cases={len(ratios)} geomean_fix_over_main={geo:.4f} "
        f"max={max_r:.4f} ({max_case}) above_1.05={len(above)}"
    )
    for case, r in sorted(above.items(), key=lambda kv: -kv[1]):
        a, b = fix[case], main[case]
        print(
            f"  {case} main={b['median_ns']} ({b['iqr_ns']}) "
            f"fix={a['median_ns']} ({a['iqr_ns']}) ratio={r:.4f}"
        )

with (fix_root / "comparison.tsv").open("w", newline="") as fh:
    fh.write("\t".join(header) + "\n")
    for r in out_rows:
        fh.write("\t".join(r) + "\n")
with (fix_root / "comparison.csv").open("w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(header)
    writer.writerows(out_rows)
