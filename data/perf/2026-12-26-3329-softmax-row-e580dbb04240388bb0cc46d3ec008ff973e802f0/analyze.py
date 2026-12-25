"""analyze.py <campaign_dir>:
1. Summarize alternating focus rounds (`focus-r*-<side>-t<T>-<job>`) ->
   focus_rounds.{tsv,csv} and focus_summary.{tsv,csv}.
2. Summarize full 96-case grid (`grid-grid-<side>-t<T>-<job>`) ->
   comparison.{tsv,csv}.

Full 40-hex revision_after and revision_before go first in every output table.
"""
import csv
import math
import pathlib
import statistics
import sys

root = pathlib.Path(sys.argv[1])
results_dir = root / "results"


def load_rows(path: pathlib.Path) -> dict[str, dict[str, str]]:
    with path.open() as fh:
        return {r["id"].split("/", 2)[2]: r for r in csv.DictReader(fh, delimiter="\t")}


def write_table(stem: pathlib.Path, header: list[str], rows: list[list[str]]) -> None:
    with stem.with_suffix(".tsv").open("w", newline="") as fh:
        fh.write("\t".join(header) + "\n")
        for r in rows:
            fh.write("\t".join(r) + "\n")
    with stem.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def analyze_focus() -> None:
    # focus-r1-before-t1-4025
    by_key: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {}
    for p in sorted(results_dir.glob("focus-r*-*-t*-*/rows.tsv")):
        parts = p.parent.name.split("-")
        # parts: ['focus', 'r1', 'before', 't1', '<job>']
        round_tag, side, t_part = parts[1], parts[2], parts[3]
        t = t_part[1:]
        by_key[(t, round_tag, side)] = load_rows(p)

    rounds = sorted({(t, r) for (t, r, _s) in by_key})
    if not rounds:
        print("focus: no focus rounds found")
        return

    round_header = [
        "revision_after",
        "revision_before",
        "threads",
        "round",
        "case",
        "after_median_ns",
        "after_iqr_ns",
        "after_mhz_median",
        "after_host",
        "after_nproc",
        "after_job",
        "before_median_ns",
        "before_iqr_ns",
        "before_mhz_median",
        "before_host",
        "before_nproc",
        "before_job",
        "after_over_before",
    ]
    round_rows = []
    per_case: dict[tuple[str, str], list[dict[str, object]]] = {}

    for t, rtag in rounds:
        if (t, rtag, "after") not in by_key or (t, rtag, "before") not in by_key:
            continue
        after_map = by_key[(t, rtag, "after")]
        before_map = by_key[(t, rtag, "before")]
        assert after_map.keys() == before_map.keys(), f"focus case mismatch for t={t} {rtag}"
        for case in sorted(after_map):
            a, b = after_map[case], before_map[case]
            ratio = float(a["median_ns"]) / float(b["median_ns"])
            round_rows.append(
                [
                    a["revision"],
                    b["revision"],
                    t,
                    rtag,
                    case,
                    a["median_ns"],
                    a["iqr_ns"],
                    a["mhz_median"],
                    a["host"],
                    a["nproc"],
                    a["job"],
                    b["median_ns"],
                    b["iqr_ns"],
                    b["mhz_median"],
                    b["host"],
                    b["nproc"],
                    b["job"],
                    f"{ratio:.4f}",
                ]
            )
            per_case.setdefault((t, case), []).append(
                {
                    "rev_after": a["revision"],
                    "rev_before": b["revision"],
                    "round": rtag,
                    "after_ns": float(a["median_ns"]),
                    "before_ns": float(b["median_ns"]),
                    "ratio": ratio,
                    "after_mhz": float(a["mhz_median"]),
                    "before_mhz": float(b["mhz_median"]),
                    "host": a["host"],
                    "nproc": a["nproc"],
                    "after_job": a["job"],
                    "before_job": b["job"],
                }
            )

    write_table(root / "focus_rounds", round_header, round_rows)

    sum_header = [
        "revision_after",
        "revision_before",
        "threads",
        "case",
        "rounds",
        "after_med_ns",
        "after_spread_ns",
        "before_med_ns",
        "before_spread_ns",
        "ratio_median",
        "ratio_min",
        "ratio_max",
        "ratio_spread",
        "rounds_gt_1_05",
        "status",
        "after_mhz_min",
        "before_mhz_min",
        "host",
        "nproc",
        "after_jobs",
        "before_jobs",
    ]
    sum_rows = []
    print("=== Alternating Focus Summary (>1.05 repeat criterion across rounds) ===")
    for (t, case), recs in sorted(per_case.items()):
        after_vals = [r["after_ns"] for r in recs]
        before_vals = [r["before_ns"] for r in recs]
        ratios = [r["ratio"] for r in recs]
        n = len(recs)
        gt105 = sum(1 for x in ratios if x > 1.05)
        med_ratio = statistics.median(ratios)
        # Repeat criterion: regression > 1.05 repeats across rounds (median > 1.05 and all rounds > 1.05).
        # If not repeating consistently across alternating rounds, drop it.
        status = "REPEATS" if (med_ratio > 1.05 and gt105 == n) else "DROPPED"
        row = [
            str(recs[0]["rev_after"]),
            str(recs[0]["rev_before"]),
            t,
            case,
            str(n),
            f"{statistics.median(after_vals):.1f}",
            f"{max(after_vals) - min(after_vals):.1f}",
            f"{statistics.median(before_vals):.1f}",
            f"{max(before_vals) - min(before_vals):.1f}",
            f"{med_ratio:.4f}",
            f"{min(ratios):.4f}",
            f"{max(ratios):.4f}",
            f"{max(ratios) - min(ratios):.4f}",
            f"{gt105}/{n}",
            status,
            f"{min(r['after_mhz'] for r in recs):.1f}",
            f"{min(r['before_mhz'] for r in recs):.1f}",
            str(recs[0]["host"]),
            str(recs[0]["nproc"]),
            ",".join(str(r["after_job"]) for r in recs),
            ",".join(str(r["before_job"]) for r in recs),
        ]
        sum_rows.append(row)
        print(
            f"  t={t} {case}: n={n} ratio_med={med_ratio:.4f} "
            f"[{min(ratios):.4f}, {max(ratios):.4f}] spread={max(ratios)-min(ratios):.4f} "
            f">1.05={gt105}/{n} -> {status}"
        )
    write_table(root / "focus_summary", sum_header, sum_rows)


def analyze_grid() -> None:
    cells: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for p in sorted(results_dir.glob("grid-grid-*-t*-*/rows.tsv")):
        parts = p.parent.name.split("-")
        # parts: ['grid', 'grid', '<side>', 't<T>', '<job>']
        side, t = parts[2], parts[3][1:]
        cells[(side, t)] = load_rows(p)

    header = [
        "revision_after",
        "revision_before",
        "threads",
        "case",
        "after_median_ns",
        "after_iqr_ns",
        "after_mhz_median",
        "after_host",
        "after_nproc",
        "after_job",
        "before_median_ns",
        "before_iqr_ns",
        "before_mhz_median",
        "before_host",
        "before_nproc",
        "before_job",
        "after_over_before",
    ]
    out_rows = []
    print("=== Full 96-case Grid Summary ===")
    for t in ("1", "8"):
        if ("after", t) not in cells or ("before", t) not in cells:
            print(f"  t={t}: grid incomplete")
            continue
        after_map, before_map = cells[("after", t)], cells[("before", t)]
        assert after_map.keys() == before_map.keys(), f"grid case mismatch for t={t}"
        ratios = {}
        for case in sorted(after_map):
            a, b = after_map[case], before_map[case]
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
                    a["mhz_median"],
                    a["host"],
                    a["nproc"],
                    a["job"],
                    b["median_ns"],
                    b["iqr_ns"],
                    b["mhz_median"],
                    b["host"],
                    b["nproc"],
                    b["job"],
                    f"{ratio:.4f}",
                ]
            )
        geo = math.exp(sum(map(math.log, ratios.values())) / len(ratios))
        above = {c: r for c, r in ratios.items() if r > 1.05}
        max_case, max_r = max(ratios.items(), key=lambda kv: kv[1])
        min_case, min_r = min(ratios.items(), key=lambda kv: kv[1])
        print(
            f"  t={t}: cases={len(ratios)} geomean={geo:.4f} "
            f"median={statistics.median(ratios.values()):.4f} "
            f"min={min_r:.4f} ({min_case}) max={max_r:.4f} ({max_case}) "
            f"above_1.05={len(above)}"
        )
        for case, r in sorted(above.items(), key=lambda kv: -kv[1]):
            a, b = after_map[case], before_map[case]
            print(
                f"    >1.05 {case}: before={b['median_ns']} ({b['iqr_ns']}) "
                f"after={a['median_ns']} ({a['iqr_ns']}) ratio={r:.4f}"
            )
    if out_rows:
        write_table(root / "comparison", header, out_rows)


if __name__ == "__main__":
    analyze_focus()
    analyze_grid()
