"""analyze.py <campaign_dir>: combine results/*/rows.tsv into rows.{tsv,csv}
and summary.{tsv,csv,md}.

One summary row per (threads, case): before/after per-round medians, medians
across the alternating rounds, after/before ratio, round spread, gate flag
(ratio > 1.05), MHz, host/CPU state and the Slurm job ids of each round.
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
            cells.setdefault((r["threads"], r["side"], r["round"]), {})[case] = r
combined.sort(key=lambda r: (int(r[4]), r[5], r[1], r[3]))
if combined:
    write_table(root / "rows", header, combined)
    print(f"rows={len(combined)}")
else:
    sys.exit("no result rows found")

rounds = sorted({rnd for _, _, rnd in cells}, key=lambda x: int(x.lstrip("r")))
threads_list = sorted({int(t) for t, _, _ in cells})
cases = sorted({c for key in cells for c in cells[key]})
if not cases or not rounds:
    sys.exit("no results")

summary_header = [
    "threads",
    "case",
    "form",
    "dtype",
    "shape",
    "axis",
    "mode",
]
summary_header += [f"before_{rnd}_ns" for rnd in rounds]
summary_header += [f"after_{rnd}_ns" for rnd in rounds]
summary_header += [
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
summary_header += [f"ratio_{rnd}" for rnd in rounds]
summary_header += [
    "ratio_min",
    "ratio_max",
    "gate_over_1_05",
    "mhz_median_before",
    "mhz_median_after",
    "host",
    "nproc",
    "nproc_all",
    "governor",
    "boost",
    "revision_before",
    "revision_after",
    "before_jobs",
    "after_jobs",
]

summary_rows: list[list[str]] = []
ratios_by_thread: dict[int, list[float]] = {}
ratios_all: list[float] = []
for threads in threads_list:
    for case in cases:
        bs = [cells.get((str(threads), "before", rnd), {}).get(case) for rnd in rounds]
        as_ = [cells.get((str(threads), "after", rnd), {}).get(case) for rnd in rounds]
        common = [i for i in range(len(rounds)) if bs[i] and as_[i]]
        if not common:
            print(f"WARN incomplete case threads={threads} {case}", file=sys.stderr)
            continue
        if len(common) != len(rounds):
            print(
                f"WARN partial case threads={threads} {case} rounds={len(common)}/{len(rounds)}",
                file=sys.stderr,
            )
        bvals = [float(bs[i]["median_ns"]) for i in common]
        avals = [float(as_[i]["median_ns"]) for i in common]
        bm = statistics.median(bvals)
        am = statistics.median(avals)
        ratio = am / bm
        rvals = [a / b for a, b in zip(avals, bvals)]
        ratios_by_thread.setdefault(threads, []).append(ratio)
        ratios_all.append(ratio)
        bmin, bmax = min(bvals), max(bvals)
        amin, amax = min(avals), max(avals)
        parts = case.split("/")
        form, dtype, shape, axis, mode = (
            parts[0],
            parts[1],
            parts[2],
            parts[3],
            parts[4],
        )
        first_b = bs[common[0]]
        first_a = as_[common[0]]
        mhz_b = statistics.median(
            [float(bs[i]["mhz_median"]) for i in common]
        )
        mhz_a = statistics.median(
            [float(as_[i]["mhz_median"]) for i in common]
        )
        row = [str(threads), case, form, dtype, shape, axis, mode]
        row += [f"{float(bs[i]['median_ns']):.1f}" if bs[i] else "" for i in range(len(rounds))]
        row += [f"{float(as_[i]['median_ns']):.1f}" if as_[i] else "" for i in range(len(rounds))]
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
        row += [
            f"{float(as_[i]['median_ns']) / float(bs[i]['median_ns']):.4f}"
            if bs[i] and as_[i]
            else ""
            for i in range(len(rounds))
        ]
        row += [
            f"{min(rvals):.4f}",
            f"{max(rvals):.4f}",
            "1" if ratio > 1.05 else "0",
            f"{mhz_b:.1f}",
            f"{mhz_a:.1f}",
            first_a["host"],
            first_a["nproc"],
            first_a["nproc_all"],
            first_a["governor"],
            first_a["boost"],
            first_b["revision"],
            first_a["revision"],
            ",".join(bs[i]["job"] for i in common),
            ",".join(as_[i]["job"] for i in common),
        ]
        summary_rows.append(row)

if summary_rows:
    write_table(root / "summary", summary_header, summary_rows)
    print(f"summary_cases={len(summary_rows)}")


def stats(rs: list[float]) -> tuple[float, float, float, float, int]:
    gm = math.exp(sum(math.log(x) for x in rs) / len(rs))
    med = statistics.median(rs)
    return gm, med, min(rs), max(rs), sum(1 for x in rs if x > 1.05)


md_lines = ["# p389.1 tenferro-rs#3486 SoftmaxRow VJP summary", ""]
for threads in threads_list:
    rs = ratios_by_thread.get(threads, [])
    if not rs:
        continue
    gm, med, lo, hi, over = stats(rs)
    line = (
        f"- threads={threads}: n={len(rs)} geomean={gm:.4f} median={med:.4f} "
        f"min={lo:.4f} max={hi:.4f} over_1.05={over}"
    )
    print(line)
    md_lines.append(line)
if ratios_all:
    gm, med, lo, hi, over = stats(ratios_all)
    line = (
        f"- ALL: n={len(ratios_all)} geomean={gm:.4f} median={med:.4f} "
        f"min={lo:.4f} max={hi:.4f} over_1.05={over}"
    )
    print(line)
    md_lines.append(line)
md_lines.append("")
md_lines.append("## Cases above 1.05")
md_lines.append("")
over_rows = [r for r in summary_rows if r[summary_header.index("gate_over_1_05")] == "1"]
if over_rows:
    md_lines.append("| threads | case | before ns | after ns | ratio |")
    md_lines.append("| --- | --- | ---: | ---: | ---: |")
    for r in over_rows:
        md_lines.append(
            f"| {r[0]} | `{r[1]}` | {r[summary_header.index('before_median_ns')]} | "
            f"{r[summary_header.index('after_median_ns')]} | {r[summary_header.index('after_over_before')]} |"
        )
else:
    md_lines.append("None.")
md_lines.append("")
(root / "summary.md").write_text("\n".join(md_lines) + "\n")
