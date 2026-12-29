"""analyze.py <campaign_dir>: combine results/*/rows.tsv into rows.{tsv,csv}.

Stage A records the `before` side only; when a later stage adds `after` cells,
also writes comparison.{tsv,csv} of after/before medians per case.
"""
import csv
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
results_dir = root / "results"
header = [
    "revision",
    "side",
    "tag",
    "threads",
    "id",
    "median_ns",
    "iqr_ns",
    "mhz_median",
    "mhz_min",
    "freq_samples",
    "host",
    "nproc",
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
by_side: dict[str, dict[str, dict[str, str]]] = {}
for path in sorted(results_dir.glob("*/rows.tsv")):
    with path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            combined.append([r[h] for h in header])
            by_side.setdefault(r["side"], {})[r["id"].split("/", 2)[2]] = r
combined.sort(key=lambda r: (r[1], r[2], r[4]))
if combined:
    write_table(root / "rows", header, combined)
    print(f"rows={len(combined)}")

if "before" in by_side and "after" in by_side:
    before, after = by_side["before"], by_side["after"]
    common = sorted(set(before) & set(after))
    cmp_header = [
        "revision_after",
        "revision_before",
        "threads",
        "case",
        "after_median_ns",
        "after_iqr_ns",
        "after_mhz_median",
        "before_median_ns",
        "before_iqr_ns",
        "before_mhz_median",
        "host",
        "nproc",
        "after_job",
        "before_job",
        "after_over_before",
    ]
    cmp_rows = []
    for case in common:
        a, b = after[case], before[case]
        ratio = float(a["median_ns"]) / float(b["median_ns"])
        cmp_rows.append(
            [
                a["revision"],
                b["revision"],
                a["threads"],
                case,
                a["median_ns"],
                a["iqr_ns"],
                a["mhz_median"],
                b["median_ns"],
                b["iqr_ns"],
                b["mhz_median"],
                a["host"],
                a["nproc"],
                a["job"],
                b["job"],
                f"{ratio:.4f}",
            ]
        )
    write_table(root / "comparison", cmp_header, cmp_rows)
    print(f"comparison_cases={len(cmp_rows)}")
