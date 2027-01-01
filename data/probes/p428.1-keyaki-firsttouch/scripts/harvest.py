#!/usr/bin/env python3
"""Harvest p428.1 keyaki TSV rows into table.tsv and table.md."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

PROBE_DIR = Path(__file__).resolve().parent.parent
RES = PROBE_DIR / "results"


def load_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def med_iqr(vals: list[float]) -> tuple[float, float, float, float]:
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    if n >= 4:
        q1 = statistics.median(s[: n // 2])
        q3 = statistics.median(s[(n + 1) // 2 :])
        iqr = q3 - q1
    else:
        iqr = s[-1] - s[0]
    return med, iqr, s[0], s[-1]


def fmt_cell(rows: list[dict[str, str]], ms_key: str, flt_key: str, fpp_key: str) -> str:
    if not rows:
        return "—"
    ms = [float(r[ms_key]) for r in rows]
    flts = [int(r[flt_key]) for r in rows]
    fpps = [float(r[fpp_key]) for r in rows]
    m_ms, _, _, _ = med_iqr(ms)
    m_flt = int(round(statistics.median(flts)))
    m_fpp = statistics.median(fpps)
    return f"{m_ms:.2f} ({m_flt:,} / {m_fpp:.2f}x)"


def build_summary_rows(
    tf_rows: list[dict[str, str]], g71_rows: list[dict[str, str]]
) -> list[dict[str, str]]:
    summary: list[dict[str, str]] = []

    tf_groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    tf_order: list[tuple[str, ...]] = []
    for r in tf_rows:
        key = (
            r["suite"],
            r["build_label"],
            r["arm"],
            r["op"],
            r["shape_label"],
            r["threads"],
            r["output_mode"],
            r["ft_mode"],
            r["gemm_71_strips"],
            r["pool_cap_env"],
        )
        if key not in tf_groups:
            tf_order.append(key)
        tf_groups[key].append(r)

    for key in tf_order:
        rows = tf_groups[key]
        r0 = rows[0]
        m_ms, iqr, lo, hi = med_iqr([float(r["elapsed_ms"]) for r in rows])
        gf = statistics.median([float(r["gflops"]) for r in rows])
        flt = int(round(statistics.median([int(r["minflt"]) for r in rows])))
        fpp = statistics.median([float(r["minflt_per_page"]) for r in rows])
        mhz_med = statistics.median([float(r["mhz_med"]) for r in rows])
        mhz_min = min(float(r["mhz_min"]) for r in rows)
        mhz_max = max(float(r["mhz_max"]) for r in rows)
        digests = sorted({r["digest"] for r in rows})
        summary.append(
            {
                "dataset": "tenferro",
                "suite": r0["suite"],
                "build_label": r0["build_label"],
                "arm": r0["arm"],
                "op": r0["op"],
                "shape_label": r0["shape_label"],
                "m": r0["m"],
                "k": r0["k"],
                "n_cols": r0["n"],
                "bytes": r0["bytes"],
                "pages": r0["pages"],
                "output_mode": r0["output_mode"],
                "ft_mode": r0["ft_mode"],
                "gemm_71_strips": r0["gemm_71_strips"],
                "pool_cap_env": r0["pool_cap_env"],
                "threads": r0["threads"],
                "n_samples": str(len(rows)),
                "med_ms": f"{m_ms:.3f}",
                "iqr_ms": f"{iqr:.3f}",
                "min_ms": f"{lo:.3f}",
                "max_ms": f"{hi:.3f}",
                "med_gflops": f"{gf:.2f}",
                "med_minflt": str(flt),
                "med_flt_per_page": f"{fpp:.3f}",
                "mhz_med": f"{mhz_med:.1f}",
                "mhz_min": f"{mhz_min:.1f}",
                "mhz_max": f"{mhz_max:.1f}",
                "digest": ",".join(digests),
                "git_head": r0["git_head"],
                "gemm_head": r0["gemm_head"],
            }
        )

    g71_groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    g71_order: list[tuple[str, ...]] = []
    for r in g71_rows:
        key = (
            r["suite"],
            r["arm"],
            r["m"],
            r["k"],
            r["n"],
            r["threads"],
            r["touched"],
            r["populate"],
            r["gemm_71_strips"],
        )
        if key not in g71_groups:
            g71_order.append(key)
        g71_groups[key].append(r)

    for key in g71_order:
        rows = g71_groups[key]
        r0 = rows[0]
        m_ms, iqr, lo, hi = med_iqr([float(r["median_ms"]) for r in rows])
        gf = statistics.median([float(r["gflops"]) for r in rows])
        flt = int(round(statistics.median([int(r["faults"]) for r in rows])))
        fpp = statistics.median([float(r["faults_per_page"]) for r in rows])
        mhz_med = statistics.median([float(r["mhz_med"]) for r in rows])
        mhz_min = min(float(r["mhz_min"]) for r in rows)
        mhz_max = max(float(r["mhz_max"]) for r in rows)
        digests = sorted({r["digest"] for r in rows})
        m_val, k_val, n_val = int(r0["m"]), int(r0["k"]), int(r0["n"])
        out_bytes = m_val * n_val * 8
        out_mode = "touched" if r0["touched"] == "true" else (
            "populate" if r0["populate"] == "true" else "fresh"
        )
        summary.append(
            {
                "dataset": "gemm71",
                "suite": r0["suite"],
                "build_label": "gemm71",
                "arm": r0["arm"],
                "op": "gemm",
                "shape_label": f"{m_val}x{k_val}x{n_val}",
                "m": r0["m"],
                "k": r0["k"],
                "n_cols": r0["n"],
                "bytes": str(out_bytes),
                "pages": r0["pages"],
                "output_mode": out_mode,
                "ft_mode": "n/a",
                "gemm_71_strips": r0["gemm_71_strips"],
                "pool_cap_env": "n/a",
                "threads": r0["threads"],
                "n_samples": str(len(rows)),
                "med_ms": f"{m_ms:.3f}",
                "iqr_ms": f"{iqr:.3f}",
                "min_ms": f"{lo:.3f}",
                "max_ms": f"{hi:.3f}",
                "med_gflops": f"{gf:.2f}",
                "med_minflt": str(flt),
                "med_flt_per_page": f"{fpp:.3f}",
                "mhz_med": f"{mhz_med:.1f}",
                "mhz_min": f"{mhz_min:.1f}",
                "mhz_max": f"{mhz_max:.1f}",
                "digest": ",".join(digests),
                "git_head": r0["git_head"],
                "gemm_head": r0["git_head"],
            }
        )

    return summary


def write_table_tsv(summary: list[dict[str, str]], path: Path) -> None:
    fieldnames = [
        "dataset",
        "suite",
        "build_label",
        "arm",
        "op",
        "shape_label",
        "m",
        "k",
        "n_cols",
        "bytes",
        "pages",
        "output_mode",
        "ft_mode",
        "gemm_71_strips",
        "pool_cap_env",
        "threads",
        "n_samples",
        "med_ms",
        "iqr_ms",
        "min_ms",
        "max_ms",
        "med_gflops",
        "med_minflt",
        "med_flt_per_page",
        "mhz_med",
        "mhz_min",
        "mhz_max",
        "digest",
        "git_head",
        "gemm_head",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(summary)


def write_table_md(
    tf_rows: list[dict[str, str]],
    g71_rows: list[dict[str, str]],
    bin_rows: list[dict[str, str]],
    summary: list[dict[str, str]],
    path: Path,
) -> None:
    out: list[str] = []
    out.append("# p428.1 / p428.2 keyaki first-touch — Full Harvested Tables\n")
    out.append(
        f"Generated from `results/tenferro_rows.tsv` + `results/tenferro_rows_job3.tsv` "
        f"({len(tf_rows):,} rows) and `results/gemm71_rows.tsv` + `results/gemm71_rows_job3.tsv` "
        f"({len(g71_rows):,} rows) by `scripts/harvest.py`.\n"
    )

    out.append("## Built Binaries & Lockfiles\n")
    out.append("| build_label | bin_sha256 | lock_sha256 | git_head | gemm_head |")
    out.append("| --- | --- | --- | --- | --- |")
    for r in bin_rows:
        out.append(
            f"| `{r['build_label']}` | `{r['bin_sha256']}` | `{r['lock_sha256']}` | `{r['git_head']}` | `{r['gemm_head']}` |"
        )

    out.append(f"\n## Complete Grouped Summary (`tenferro_rows.tsv`: {sum(1 for r in summary if r['dataset']=='tenferro')} groups)\n")
    out.append("| suite | build_label | arm | op | shape | T | mode | ft_mode | strips | pool | n | med_ms | iqr_ms | min..max ms | GF/s | med_minflt | flt/page | MHz med/min |")
    out.append("| --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in summary:
        if r["dataset"] != "tenferro":
            continue
        out.append(
            f"| `{r['suite']}` | `{r['build_label']}` | `{r['arm']}` | `{r['op']}` | `{r['shape_label']}` | "
            f"{r['threads']} | `{r['output_mode']}` | `{r['ft_mode']}` | `{r['gemm_71_strips']}` | `{r['pool_cap_env']}` | "
            f"{r['n_samples']} | {float(r['med_ms']):.2f} | {float(r['iqr_ms']):.2f} | "
            f"{float(r['min_ms']):.2f}..{float(r['max_ms']):.2f} | {float(r['med_gflops']):.1f} | "
            f"{int(r['med_minflt']):,} | {float(r['med_flt_per_page']):.2f} | "
            f"{float(r['mhz_med']):.0f}/{float(r['mhz_min']):.0f} |"
        )

    out.append(f"\n## Complete Grouped Summary (`gemm71_rows.tsv`: {sum(1 for r in summary if r['dataset']=='gemm71')} groups)\n")
    out.append("| suite | arm | shape (MxKxN) | T | mode | strips | n | med_ms | iqr_ms | min..max ms | GF/s | med_faults | flt/page | MHz med/min |")
    out.append("| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in summary:
        if r["dataset"] != "gemm71":
            continue
        out.append(
            f"| `{r['suite']}` | `{r['arm']}` | `{r['shape_label']}` | "
            f"{r['threads']} | `{r['output_mode']}` | `{r['gemm_71_strips']}` | "
            f"{r['n_samples']} | {float(r['med_ms']):.2f} | {float(r['iqr_ms']):.2f} | "
            f"{float(r['min_ms']):.2f}..{float(r['max_ms']):.2f} | {float(r['med_gflops']):.1f} | "
            f"{int(r['med_minflt']):,} | {float(r['med_flt_per_page']):.2f} | "
            f"{float(r['mhz_med']):.0f}/{float(r['mhz_min']):.0f} |"
        )

    path.write_text("\n".join(out) + "\n")


def main() -> None:
    tf_rows = load_tsv(RES / "tenferro_rows.tsv") + load_tsv(
        RES / "tenferro_rows_job3.tsv"
    )
    g71_rows = load_tsv(RES / "gemm71_rows.tsv") + load_tsv(
        RES / "gemm71_rows_job3.tsv"
    )
    bin_rows = load_tsv(RES / "binaries_sha256.tsv")
    summary = build_summary_rows(tf_rows, g71_rows)
    write_table_tsv(summary, PROBE_DIR / "table.tsv")
    write_table_md(tf_rows, g71_rows, bin_rows, summary, PROBE_DIR / "table.md")
    print(
        f"Harvested {len(tf_rows)} tenferro rows and {len(g71_rows)} gemm71 rows "
        f"-> {len(summary)} grouped rows in table.tsv and table.md"
    )


if __name__ == "__main__":
    main()
