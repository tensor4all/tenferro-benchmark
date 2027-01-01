#!/usr/bin/env python3
"""Harvest Job 3 (p428.2) keyaki TSV rows and cross-check with Job 1/2."""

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


def main() -> None:
    g71_j3 = load_tsv(RES / "gemm71_rows_job3.tsv")
    tf_j3 = load_tsv(RES / "tenferro_rows_job3.tsv")
    bin_rows = load_tsv(RES / "binaries_sha256.tsv")
    bin_map = {r["build_label"]: r["bin_sha256"] for r in bin_rows}

    g71_j12 = load_tsv(RES / "gemm71_rows.tsv")
    tf_j12 = load_tsv(RES / "tenferro_rows.tsv")

    print("# p428.2 Job 3 Keyaki Harvest\n")
    print("## 1. Row Counts & Provenance Audit\n")
    print(f"- `gemm71_rows_job3.tsv`: **{len(g71_j3)}** rows (expected 9)")
    print(f"- `tenferro_rows_job3.tsv`: **{len(tf_j3)}** rows (expected 5)")

    for label, rows, sha_fn in [
        ("gemm71_rows_job3.tsv", g71_j3, lambda r: bin_map.get("gemm71")),
        ("tenferro_rows_job3.tsv", tf_j3, lambda r: bin_map.get(r["build_label"])),
    ]:
        if not rows:
            print(f"- {label}: EMPTY")
            continue
        hosts = sorted({r["host"] for r in rows})
        govs = sorted({r["governor"] for r in rows})
        boosts = sorted({r["boost"] for r in rows})
        nprocs = sorted({r["nproc"] for r in rows})
        cpus = sorted({r["cpus_allowed"] for r in rows})
        mhz_meds = [float(r["mhz_med"]) for r in rows]
        mhz_mins = [float(r["mhz_min"]) for r in rows]
        mhz_maxs = [float(r["mhz_max"]) for r in rows]
        sha_bad = sum(1 for r in rows if r["bin_sha"] != sha_fn(r))
        print(
            f"- {label}: host={hosts}, governor={govs}, boost={boosts}, nproc={nprocs}, "
            f"cpus_allowed={cpus}, mhz_med={min(mhz_meds):.1f}..{max(mhz_meds):.1f}, "
            f"mhz_min={min(mhz_mins):.1f}..{max(mhz_mins):.1f}, "
            f"mhz_max={min(mhz_maxs):.1f}..{max(mhz_maxs):.1f}, bin_sha_mismatches={sha_bad}"
        )

    if tf_j3:
        flt_bad = sum(1 for r in tf_j3 if r["minflt"] != r["ru_minflt"])
        print(
            f"- `tenferro_rows_job3.tsv` minflt vs ru_minflt mismatches: **{flt_bad}** / {len(tf_j3)}"
        )
    if g71_j3:
        chk_bad = [r for r in g71_j3 if r["check_faults_ok"] != "pass"]
        print(f"- `gemm71_rows_job3.tsv` check_faults_ok failures: **{len(chk_bad)}**")

    print("\n## 2. Digest Verification (vs Job 1/2)\n")
    j12_g71_digs = {
        r["digest"]
        for r in g71_j12
        if r["m"] == "500" and r["k"] == "2000" and r["n"] == "250000"
    }
    j3_g71_digs = {r["digest"] for r in g71_j3}
    print(
        f"- `gemm71` `500x2000x250000` Job 3 digests: {sorted(j3_g71_digs)} "
        f"(Job 1/2: {sorted(j12_g71_digs)}, match={j3_g71_digs == j12_g71_digs})"
    )

    j12_tf_digs = {
        r["digest"]
        for r in tf_j12
        if r["op"] == "dot" and r["shape_label"] == "500x2000x250000"
    }
    j3_tf_digs = {r["digest"] for r in tf_j3}
    print(
        f"- `tenferro` `500x2000x250000` Job 3 digests: {sorted(j3_tf_digs)} "
        f"(Job 1/2: {sorted(j12_tf_digs)}, match={j3_tf_digs == j12_tf_digs})"
    )

    print("\n## 3. `gemm71_touched` 1T `500x2000x250000` (3 rounds x 3 arms)\n")
    by_arm: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in g71_j3:
        by_arm[r["arm"]].append(r)
    base_ms = (
        statistics.median([float(r["median_ms"]) for r in by_arm["baseline"]])
        if by_arm["baseline"]
        else None
    )
    print(
        "| arm | n | med_ms | iqr_ms | min..max ms | delta vs baseline | GF/s | med_faults | flt/page | digest |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for arm in ["baseline", "strips_all", "strips_first"]:
        rows = by_arm[arm]
        if not rows:
            continue
        m_ms, iqr, lo, hi = med_iqr([float(r["median_ms"]) for r in rows])
        gf = statistics.median([float(r["gflops"]) for r in rows])
        flt = int(round(statistics.median([int(r["faults"]) for r in rows])))
        fpp = statistics.median([float(r["faults_per_page"]) for r in rows])
        delta = f"{(m_ms / base_ms - 1) * 100:+.2f}%" if base_ms else "—"
        dig = ",".join(sorted({r["digest"] for r in rows}))
        print(
            f"| `{arm}` | {len(rows)} | {m_ms:.2f} | {iqr:.2f} | {lo:.2f}..{hi:.2f} | "
            f"{delta} | {gf:.2f} | {flt:,} | {fpp:.3f} | `{dig}` |"
        )

    print("\n## 4. `hero_3517_main` 1T Round 2 Missing 5 Rows (`500x2000x250000`)\n")
    print(
        "| arm | round | order | elapsed_ms | GF/s | minflt | ru_minflt | flt/page | mhz_med | digest |"
    )
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for r in tf_j3:
        print(
            f"| `{r['arm']}` | {r['round']} | {r['order']} | {float(r['elapsed_ms']):.3f} | "
            f"{float(r['gflops']):.2f} | {int(r['minflt']):,} | {int(r['ru_minflt']):,} | "
            f"{float(r['minflt_per_page']):.3f} | {float(r['mhz_med']):.1f} | `{r['digest']}` |"
        )

    print(
        "\n### Combined `hero_3517_main` 1T `500x2000x250000` (Job 2 + Job 3, 3 rounds)\n"
    )
    comb: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in tf_j12 + tf_j3:
        if (
            r["suite"] == "hero_3517_main"
            and r["shape_label"] == "500x2000x250000"
            and r["threads"] == "1"
        ):
            comb[r["arm"]].append(r)
    print("| arm | n | med_ms | min..max ms | GF/s | med_minflt | flt/page |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in [
        "main_base",
        "main_now",
        "main_touched_first",
        "main_touched_output",
        "main_71_first",
        "main_71_all",
        "main_both_first",
    ]:
        rows = comb[arm]
        if not rows:
            continue
        m_ms, _, lo, hi = med_iqr([float(r["elapsed_ms"]) for r in rows])
        gf = statistics.median([float(r["gflops"]) for r in rows])
        flt = int(round(statistics.median([int(r["minflt"]) for r in rows])))
        fpp = statistics.median([float(r["minflt_per_page"]) for r in rows])
        print(
            f"| `{arm}` | {len(rows)} | {m_ms:.2f} | {lo:.2f}..{hi:.2f} | {gf:.2f} | {flt:,} | {fpp:.3f} |"
        )


if __name__ == "__main__":
    main()
