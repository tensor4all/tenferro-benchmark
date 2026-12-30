"""analyze.py <campaign_dir>: combine results/*/rows.tsv into rows.{tsv,csv} and
comparison.{tsv,csv} (before/after median per case across the alternating rounds).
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
    "side",
    "tag",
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
    "strided_rs",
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
cells: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
for path in sorted(results_dir.glob("*/rows.tsv")):
    with path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            combined.append([r.get(h, "") for h in header])
            case = r["id"].split("/", 2)[2]
            cells.setdefault((r["side"], r["tag"], r["round"]), {})[case] = r
combined.sort(key=lambda r: (r[1], r[2], r[3], r[5]))
if combined:
    write_table(root / "rows", header, combined)
    print(f"rows={len(combined)}")

forms = ["log_softmax", "masked_softmax", "masked_log_softmax"]
paths = ["eager_forward", "traced_forward", "eager_backward", "traced_forward_backward"]

cases = set()
for key in cells:
    cases |= set(cells[key])
cases = sorted(cases)

cmp_header = [
    "revision_after",
    "revision_before",
    "strided_rs",
    "strided_rs_before",
    "threads",
    "case",
    "before_r1_ns",
    "before_r2_ns",
    "after_r1_ns",
    "after_r2_ns",
    "before_median_ns",
    "after_median_ns",
    "after_over_before",
    "ratio_r1",
    "ratio_r2",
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
    def get(side: str, form: str, rnd: str) -> dict[str, str] | None:
        return cells.get((side, form, rnd), {}).get(case)

    form = case.split("/", 1)[0]
    tag_for = {"log_softmax": "log", "masked_softmax": "masked", "masked_log_softmax": "masked-log"}
    tag = tag_for[form]
    b1 = get("before", tag, "r1")
    b2 = get("before", tag, "r2")
    a1 = get("after", tag, "r1")
    a2 = get("after", tag, "r2")
    if not (b1 and b2 and a1 and a2):
        print(f"WARN incomplete case {case}", file=sys.stderr)
        continue
    bm = statistics.median([float(b1["median_ns"]), float(b2["median_ns"])])
    am = statistics.median([float(a1["median_ns"]), float(a2["median_ns"])])
    ratio = am / bm
    r1 = float(a1["median_ns"]) / float(b1["median_ns"])
    r2 = float(a2["median_ns"]) / float(b2["median_ns"])
    ratios.append((case, ratio, r1, r2))
    cmp_rows.append(
        [
            a1["revision"],
            b1["revision"],
            a1.get("strided_rs", ""),
            b1.get("strided_rs", ""),
            a1["threads"],
            case,
            b1["median_ns"],
            b2["median_ns"],
            a1["median_ns"],
            a2["median_ns"],
            f"{bm:.1f}",
            f"{am:.1f}",
            f"{ratio:.4f}",
            f"{r1:.4f}",
            f"{r2:.4f}",
            a1["host"],
            a1["nproc"],
            a1["nproc_all"],
            a1["governor"],
            a1["boost"],
            f"{b1['job']},{b2['job']}",
            f"{a1['job']},{a2['job']}",
        ]
    )
if cmp_rows:
    write_table(root / "comparison", cmp_header, cmp_rows)
    print(f"comparison_cases={len(cmp_rows)}")


def stats(rs: list[float]) -> tuple[float, float, float, float, int]:
    gm = math.exp(sum(math.log(x) for x in rs) / len(rs))
    med = statistics.median(rs)
    return gm, med, min(rs), max(rs), sum(1 for x in rs if x > 1.05)


if ratios:
    rs = [r for _, r, _, _ in ratios]
    gm, med, lo, hi, over = stats(rs)
    print(f"ALL n={len(rs)} geomean={gm:.4f} median={med:.4f} min={lo:.4f} max={hi:.4f} >1.05={over}")
    for form in forms:
        sub = [r for c, r, _, _ in ratios if c.startswith(form + "/")]
        if sub:
            gm, med, lo, hi, over = stats(sub)
            print(f"FORM {form} n={len(sub)} geomean={gm:.4f} min={lo:.4f} max={hi:.4f} >1.05={over}")
    for p in paths:
        sub = [r for c, r, _, _ in ratios if c.endswith("/" + p)]
        if sub:
            gm, med, lo, hi, over = stats(sub)
            print(f"PATH {p} n={len(sub)} geomean={gm:.4f} min={lo:.4f} max={hi:.4f} >1.05={over}")
    # Round agreement: both rounds on the same side of 1.05.
    disagree = sum(1 for _, _, r1, r2 in ratios if (r1 > 1.05) != (r2 > 1.05))
    print(f"ROUND_DISAGREE (>1.05) = {disagree}/{len(ratios)}")
