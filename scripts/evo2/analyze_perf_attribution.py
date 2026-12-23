#!/usr/bin/env python3
"""Summarize evo2 perf attribution cells (tenferro-rs#3148).

Reads $EVO2_PERF_ROOT/cells/<cell>/{meta.txt,measure_*.json,perf_symbol_srcline.txt,
perf_pid.txt,power_before.txt,power_after.txt,mhz_summary.json} written by
scripts/evo2/perf_attribution.sbatch and writes:
  - attribution-tables.md: measurement table, top symbols, gap decompositions
  - summary.json: the same numbers in machine-readable form
  - measurement.tsv: one row per cell

Optional --kallsyms resolves `[k] 0x...` perf rows against a runtime kallsyms
list (extracted kernel image), as in the earlier 3148 record.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import statistics
from pathlib import Path

CELLS = [
    "compute_t1",
    "compute_t8",
    "untracked_t1",
    "untracked_t8",
    "tracked_fwd_t1",
    "tracked_fwd_t8",
    "tracked_bwd_t1",
    "tracked_bwd_t8",
]

GAPS = [
    ("untracked_t1", "compute_t1"),
    ("untracked_t8", "compute_t8"),
    ("compute_t8", "compute_t1"),
    ("untracked_t8", "untracked_t1"),
    ("tracked_fwd_t1", "untracked_t1"),
    ("tracked_fwd_t8", "untracked_t8"),
    ("tracked_bwd_t1", "untracked_t1"),
    ("tracked_bwd_t8", "untracked_t8"),
]


def parse_kv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


class Kallsyms:
    def __init__(self, path: Path | None):
        self.addrs: list[int] = []
        self.names: list[str] = []
        if path is not None and path.exists():
            for line in path.read_text(errors="replace").splitlines():
                parts = line.split()
                if len(parts) < 3:
                    continue
                try:
                    addr = int(parts[0], 16)
                except ValueError:
                    continue
                self.addrs.append(addr)
                self.names.append(parts[2])
            order = sorted(range(len(self.addrs)), key=self.addrs.__getitem__)
            self.addrs = [self.addrs[i] for i in order]
            self.names = [self.names[i] for i in order]

    def lookup(self, addr: int) -> str | None:
        if not self.addrs:
            return None
        idx = bisect.bisect_right(self.addrs, addr) - 1
        if idx < 0:
            return None
        return self.names[idx]


KERNEL_RE = re.compile(r"^\[k\]\s+0x([0-9a-fA-F]+)$")


def pid_total_samples(path: Path) -> int:
    """Sum the sample column of `perf report --sort pid` over every PID/TID row.

    This is the full sample count of the recording. The symbol/srcline report
    drops rows below its percent limit, and a multi-threaded cell has no single
    100.00% PID row.
    """
    if not path.exists():
        return 0
    total = 0
    for line in path.read_text(errors="replace").splitlines():
        cols = line.split()
        if len(cols) >= 3 and cols[0].endswith("%") and cols[1].isdigit():
            total += int(cols[1])
    return total


def normalize_path(path: str) -> str:
    path = re.sub(r"^(?:/home/[^/]+|<home>)/\.cargo/registry/src/[^/]+/", "cargo/", path)
    path = re.sub(r"^/rustc/[0-9a-f]+/", "rustc/", path)
    return path


def resolve_symbol(symbol: str, kallsyms: Kallsyms) -> str:
    symbol = symbol.strip()
    if symbol.startswith("[.] "):
        symbol = symbol[4:]
    m = KERNEL_RE.match(symbol)
    if not m:
        return symbol
    name = kallsyms.lookup(int(m.group(1), 16))
    return f"[k] {name}" if name else symbol


def parse_perf_report(path: Path, kallsyms: Kallsyms) -> tuple[dict[str, dict], dict[str, dict]]:
    """Return (by_symbol, by_srcline) with samples and dominant locations."""
    by_symbol: dict[str, dict] = {}
    by_srcline: dict[str, dict] = {}
    if not path.exists():
        return by_symbol, by_srcline
    for line in path.read_text(errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or not s[0].isdigit():
            continue
        cols = re.split(r"\s{2,}", s)
        if len(cols) < 4 or not cols[0].endswith("%"):
            continue
        try:
            samples = int(cols[1])
        except ValueError:
            continue
        symbol = resolve_symbol(cols[2], kallsyms)
        srcline = normalize_path(cols[3].strip())
        if symbol.startswith("[k] ") and srcline == "??:0":
            srcline = symbol
        ent = by_symbol.setdefault(symbol, {"samples": 0, "lines": {}})
        ent["samples"] += samples
        ent["lines"][srcline] = ent["lines"].get(srcline, 0) + samples
        ent2 = by_srcline.setdefault(srcline, {"samples": 0, "symbols": {}})
        ent2["samples"] += samples
        ent2["symbols"][symbol] = ent2["symbols"].get(symbol, 0) + samples
    return by_symbol, by_srcline


def load_cell(root: Path, cell: str, kallsyms: Kallsyms) -> dict:
    cdir = root / "cells" / cell
    meta = parse_kv(cdir / "meta.txt")
    rounds = []
    n10_meds = []
    n100_meds = []
    for r in range(3):
        p10 = cdir / f"measure_n10_r{r}.json"
        p100 = cdir / f"measure_n100_r{r}.json"
        if not (p10.exists() and p100.exists()):
            continue

        def median_chain_ns(p: Path) -> float:
            data = json.loads(p.read_text())
            vals = [s["elapsed_ns"] / s["iterations"] for s in data["samples"]]
            return statistics.median(vals)

        m10 = median_chain_ns(p10)
        m100 = median_chain_ns(p100)
        n10_meds.append(m10)
        n100_meds.append(m100)
        rounds.append((m100 - m10) / 90.0 / 1000.0)
    if rounds:
        slope_us = statistics.median(rounds)
        slope_min = min(rounds)
        slope_max = max(rounds)
    else:
        slope_us = slope_min = slope_max = float("nan")
    by_symbol, by_srcline = parse_perf_report(cdir / "perf_symbol_srcline.txt", kallsyms)
    total = pid_total_samples(cdir / "perf_pid.txt")
    if total <= 0:
        raise SystemExit(f"{cell}: no sample rows in {cdir / 'perf_pid.txt'}")
    mhz = {}
    mp = cdir / "mhz_summary.json"
    if mp.exists():
        mhz = json.loads(mp.read_text())
    power_before = (cdir / "power_before.txt").read_text().strip() if (cdir / "power_before.txt").exists() else ""
    power_after = (cdir / "power_after.txt").read_text().strip() if (cdir / "power_after.txt").exists() else ""
    return {
        "cell": cell,
        "meta": meta,
        "rounds_us": rounds,
        "slope_us": slope_us,
        "slope_min_us": slope_min,
        "slope_max_us": slope_max,
        "n10_ns_chain": statistics.median(n10_meds) if n10_meds else float("nan"),
        "n100_ns_chain": statistics.median(n100_meds) if n100_meds else float("nan"),
        "samples": total,
        "by_symbol": by_symbol,
        "by_srcline": by_srcline,
        "mhz": mhz,
        "power_before": power_before,
        "power_after": power_after,
    }


def fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def top_symbols_table(cell: dict, limit: int = 12) -> list[str]:
    total = cell["samples"] or 1
    rows = sorted(cell["by_symbol"].items(), key=lambda kv: -kv[1]["samples"])[:limit]
    lines = [
        "| share | samples | symbol |",
        "|---:|---:|---|",
    ]
    for sym, ent in rows:
        lines.append(f"| {100.0 * ent['samples'] / total:.2f}% | {ent['samples']} | `{sym}` |")
    return lines


def dominant_line(ent: dict) -> str:
    if not ent["lines"]:
        return ""
    return max(ent["lines"].items(), key=lambda kv: kv[1])[0]


def dominant_symbol(ent: dict) -> str:
    if not ent["symbols"]:
        return ""
    return max(ent["symbols"].items(), key=lambda kv: kv[1])[0]


def gap_tables(a: dict, b: dict, kallsyms: Kallsyms) -> list[str]:
    us_a, us_b = a["slope_us"], b["slope_us"]
    gap = us_a - us_b
    tot_a = a["samples"] or 1
    tot_b = b["samples"] or 1
    lines: list[str] = []
    lines.append(f"### {a['cell']} − {b['cell']}: {fmt(us_a)} − {fmt(us_b)} = **{fmt(gap)} µs**")
    lines.append("")
    if gap <= 0:
        lines.append(f"Non-positive gap ({fmt(gap)} µs); decomposition is shown for reference only.")
        lines.append("")

    # By named function.
    syms = set(a["by_symbol"]) | set(b["by_symbol"])
    func_rows = []
    for sym in syms:
        ea = a["by_symbol"].get(sym)
        eb = b["by_symbol"].get(sym)
        sa = (ea["samples"] / tot_a) if ea else 0.0
        sb = (eb["samples"] / tot_b) if eb else 0.0
        delta = sa * us_a - sb * us_b
        loc = dominant_line(ea) if ea and (not eb or sa >= sb) else dominant_line(eb)
        func_rows.append((delta, 100 * sa, 100 * sb, sym, loc))
    positive = sorted([r for r in func_rows if r[0] > 0], key=lambda r: (-r[0], r[3]))
    negative = sorted([r for r in func_rows if r[0] < 0], key=lambda r: (r[0], r[3]))
    lines.append("**By named function** (positive contributors until cumulative ≥80% of the gap; dominant file:line shown):")
    lines.append("")
    lines.append("| delta µs | share A | share B | cum / gap | function | dominant file:line |")
    lines.append("|---:|---:|---:|---:|---|---|")
    cum = 0.0
    for delta, sa, sb, sym, loc in positive:
        cum += delta
        ratio = (100 * cum / gap) if gap > 0 else float("nan")
        lines.append(f"| {delta:+.4f} | {sa:.2f}% | {sb:.2f}% | {ratio:.1f}% | `{sym}` | `{loc}` |")
        if gap > 0 and cum >= 0.8 * gap:
            break
    lines.append("")
    lines.append("Top negative function offsets:")
    lines.append("")
    lines.append("| delta µs | share A | share B | function | dominant file:line |")
    lines.append("|---:|---:|---:|---|---|")
    for delta, sa, sb, sym, loc in negative[:8]:
        lines.append(f"| {delta:+.4f} | {sa:.2f}% | {sb:.2f}% | `{sym}` | `{loc}` |")
    lines.append("")

    # By file:line.
    keys = set(a["by_srcline"]) | set(b["by_srcline"])
    line_rows = []
    for key in keys:
        ea = a["by_srcline"].get(key)
        eb = b["by_srcline"].get(key)
        sa = (ea["samples"] / tot_a) if ea else 0.0
        sb = (eb["samples"] / tot_b) if eb else 0.0
        delta = sa * us_a - sb * us_b
        if key.startswith("[k] "):
            fn = key
        else:
            fn = dominant_symbol(ea) if ea and (not eb or sa >= sb) else dominant_symbol(eb)
        line_rows.append((delta, 100 * sa, 100 * sb, key, fn))
    positive_l = sorted([r for r in line_rows if r[0] > 0], key=lambda r: (-r[0], r[3]))
    negative_l = sorted([r for r in line_rows if r[0] < 0], key=lambda r: (r[0], r[3]))
    lines.append("**By file:line** (positive contributors until cumulative ≥80% of the gap):")
    lines.append("")
    lines.append("| delta µs | share A | share B | cum / gap | file:line | dominant function |")
    lines.append("|---:|---:|---:|---:|---|---|")
    cum = 0.0
    shown = 0
    for delta, sa, sb, key, fn in positive_l:
        cum += delta
        ratio = (100 * cum / gap) if gap > 0 else float("nan")
        lines.append(f"| {delta:+.4f} | {sa:.2f}% | {sb:.2f}% | {ratio:.1f}% | `{key}` | `{fn}` |")
        shown += 1
        if gap > 0 and cum >= 0.8 * gap:
            break
    lines.append("")
    lines.append(f"File:line rows shown: {shown}; positive {sum(r[0] for r in positive_l):.4f} µs, negative {sum(r[0] for r in negative_l):.4f} µs.")
    lines.append("")
    lines.append("Top negative file:line offsets:")
    lines.append("")
    lines.append("| delta µs | share A | share B | file:line | dominant function |")
    lines.append("|---:|---:|---:|---|---|")
    for delta, sa, sb, key, fn in negative_l[:6]:
        lines.append(f"| {delta:+.4f} | {sa:.2f}% | {sb:.2f}% | `{key}` | `{fn}` |")
    lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--kallsyms", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    out_dir = args.out_dir or root
    kallsyms = Kallsyms(args.kallsyms)
    cells = {c: load_cell(root, c, kallsyms) for c in CELLS if (root / "cells" / c).exists()}
    lines: list[str] = ["# evo2 perf attribution tables (tenferro-rs#3148)", ""]
    lines.append("## Measurements")
    lines.append("")
    lines.append("| cell | arm | threads | job | µs/op median [min–max] | N=10 ns/chain | N=100 ns/chain | perf samples | MHz active min/median/max | MHz status |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
    tsv = ["cell\tarm\tthreads\tjob\tslope_us\tmin_us\tmax_us\tn10_ns_chain\tn100_ns_chain\tperf_samples\tnproc\thost\tmhz_status\tmhz_active_min\tmhz_active_median\tmhz_active_max"]
    for name, c in cells.items():
        m = c["meta"]
        mhz = c["mhz"]
        act = (mhz.get("active_khz") or {}) if mhz else {}
        mhz_txt = (
            f"{act.get('min')}/{act.get('median')}/{act.get('max')}"
            if act
            else "n/a"
        )
        lines.append(
            f"| `{name}` | `{m.get('arm', '')}` | {m.get('threads', '')} | {m.get('job_id', '')} | "
            f"{fmt(c['slope_us'])} [{fmt(c['slope_min_us'])}–{fmt(c['slope_max_us'])}] | "
            f"{c['n10_ns_chain']:.1f} | {c['n100_ns_chain']:.1f} | {c['samples']} | {mhz_txt} | {mhz.get('status', 'n/a') if mhz else 'n/a'} |"
        )
        tsv.append(
            "\t".join(
                str(v)
                for v in [
                    name,
                    m.get("arm", ""),
                    m.get("threads", ""),
                    m.get("job_id", ""),
                    fmt(c["slope_us"]),
                    fmt(c["slope_min_us"]),
                    fmt(c["slope_max_us"]),
                    f"{c['n10_ns_chain']:.1f}",
                    f"{c['n100_ns_chain']:.1f}",
                    c["samples"],
                    m.get("nproc", ""),
                    m.get("host", ""),
                    mhz.get("status", "n/a") if mhz else "n/a",
                    act.get("min", ""),
                    act.get("median", ""),
                    act.get("max", ""),
                ]
            )
        )
    lines.append("")
    lines.append("## Top symbols per cell")
    lines.append("")
    for name, c in cells.items():
        lines.append(f"### `{name}` ({c['meta'].get('arm', '')}, {c['meta'].get('threads', '')}T, job {c['meta'].get('job_id', '')}, {c['samples']} samples)")
        lines.append("")
        lines.extend(top_symbols_table(c))
        lines.append("")
    lines.append("## Gap attribution (function + file:line)")
    lines.append("")
    lines.append("delta = share_A × µs_A − share_B × µs_B using self-sample shares from `perf_symbol_srcline.txt` over the full sample count in `perf_pid.txt`; cumulative rows stop at ≥80% of the measured gap.")
    lines.append("")
    for an, bn in GAPS:
        if an in cells and bn in cells:
            lines.extend(gap_tables(cells[an], cells[bn], kallsyms))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "attribution-tables.md").write_text("\n".join(lines) + "\n")
    (out_dir / "measurement.tsv").write_text("\n".join(tsv) + "\n")
    summary = {
        name: {
            "arm": c["meta"].get("arm", ""),
            "threads": c["meta"].get("threads", ""),
            "job_id": c["meta"].get("job_id", ""),
            "tenferro_ref": c["meta"].get("tenferro_ref", ""),
            "host": c["meta"].get("host", ""),
            "nproc": c["meta"].get("nproc", ""),
            "slope_us": c["slope_us"],
            "slope_min_us": c["slope_min_us"],
            "slope_max_us": c["slope_max_us"],
            "n10_ns_chain": c["n10_ns_chain"],
            "n100_ns_chain": c["n100_ns_chain"],
            "perf_samples": c["samples"],
            "mhz": c["mhz"],
            "power_before": c["power_before"],
            "power_after": c["power_after"],
            "rounds_us": c["rounds_us"],
        }
        for name, c in cells.items()
    }
    gaps = {}
    for an, bn in GAPS:
        if an in cells and bn in cells:
            gaps[f"{an}-{bn}"] = cells[an]["slope_us"] - cells[bn]["slope_us"]
    (out_dir / "summary.json").write_text(json.dumps({"cells": summary, "gaps": gaps}, indent=2) + "\n")
    print(f"wrote {out_dir / 'attribution-tables.md'}, {out_dir / 'summary.json'}, {out_dir / 'measurement.tsv'}")
    for name, c in cells.items():
        print(f"{name}\t{c['slope_us']:.3f} us/op\t{c['samples']} samples\tjob {c['meta'].get('job_id', '')}")
    for k, v in gaps.items():
        print(f"gap {k}\t{v:+.3f} us")


if __name__ == "__main__":
    main()
