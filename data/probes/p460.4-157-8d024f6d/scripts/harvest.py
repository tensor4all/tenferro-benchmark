#!/usr/bin/env python3
"""Concatenate cells/*.tsv into rows.tsv and build summary.tsv/summary.md/rounds.tsv.

- QR raw rows: pooled across ABBA runs, split by launch index (first = index 0,
  later = index >= 1) per (threads, gap, arm).
- QR first-call-after-gap raw rows (row qr_first): pooled per (threads, gap, arm).
- GEMM raw rows: pooled across ABBA runs per (threads, n, gap, arm).
- narrow and dot summary rows: per-run summary medians pooled across runs per
  (row, threads, variant, arm).
- wake-up (open) raw rows: pooled per (threads, gap, arm).
"""
import glob
import math
import os
import pathlib
import re
import statistics
import sys

W = pathlib.Path.cwd()
COLS = [
    "arm", "cell", "row", "kind", "threads", "variant", "n", "index", "value",
    "unit", "p05", "p95", "min", "max", "moved", "bin_sha", "host", "mhz",
    "nproc", "extra",
]
TAG_RE = re.compile(r"^(.*)_r(\d+)s(\d+)([ab])$")


def parse_variant(v):
    m = TAG_RE.match(v)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    return v, None, None, None


def pct(vals, p):
    v = sorted(vals)
    n = len(v)
    if n == 0:
        return None
    if n == 1:
        return v[0]
    k = (n - 1) * p / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return v[int(k)]
    return v[f] + (v[c] - v[f]) * (k - f)


def med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


rows = []
for path in sorted(glob.glob(str(W / "cells" / "*.tsv"))):
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != len(COLS):
                print(f"warning: {path}: {len(parts)} fields, expected {len(COLS)}", file=sys.stderr)
                continue
            rows.append(dict(zip(COLS, parts)))

with open(W / "rows.tsv", "w") as fh:
    fh.write("\t".join(COLS) + "\n")
    for r in rows:
        fh.write("\t".join(r[c] for c in COLS) + "\n")
    fh.flush()
    os.fsync(fh.fileno())

groups = {}
rounds = {}
meta = {}
mhzs = []
hosts = set()
nprocs = set()

for r in rows:
    try:
        m = float(r["mhz"])
        if m > 0:
            mhzs.append(m)
    except ValueError:
        pass
    hosts.add(r["host"])
    nprocs.add(r["nproc"])
    base, rnd, _slot, _arm = parse_variant(r["variant"])
    cell = r["cell"]
    if cell == "qr" and r["row"] == "qr" and r["kind"] == "raw":
        idx = int(r["index"])
        phase = "first" if idx == 0 else "later"
        key = (cell, "qr", r["threads"], base, phase)
    elif cell == "qr" and r["row"] == "qr_first" and r["kind"] == "raw":
        key = (cell, "qr_first", r["threads"], base, "-")
    elif cell == "gemm" and r["row"] == "gemm" and r["kind"] == "raw":
        key = (cell, "gemm", r["threads"], base, "-")
    elif cell == "wakeup" and r["row"] == "open" and r["kind"] == "raw":
        key = (cell, "open", r["threads"], base, "-")
    elif cell in ("narrow", "dot") and r["kind"] == "summary":
        key = (cell, r["row"], r["threads"], base, "-")
    else:
        continue
    try:
        val = float(r["value"])
    except (TypeError, ValueError):
        continue
    groups.setdefault(key, {}).setdefault(r["arm"], []).append(val)
    meta.setdefault(key, {}).setdefault(r["arm"], r)
    if rnd is not None:
        rounds.setdefault(key + (rnd,), {}).setdefault(r["arm"], []).append(val)

cell_order = {"qr": 0, "gemm": 1, "narrow": 2, "dot": 3, "wakeup": 4}
row_order = {"qr": 0, "qr_first": 1, "gemm": 1, "narrow": 2, "dot_general_into": 3, "open": 4}
phase_order = {"first": 0, "later": 1, "-": 2}

summary = [
    "cell\trow\tthreads\tvariant\tphase\tunit\tn_A\tA_med\tA_p05\tA_p95\t"
    "n_B\tB_med\tB_p05\tB_p95\tB_over_A\trounds_B_over_A\thost\tmhz\tnproc\tbin_sha_B\tA_extra\tB_extra"
]
round_rows = ["cell\trow\tthreads\tvariant\tphase\tround\tA\tB\tB_over_A\tA_n\tB_n"]

def sort_key(k):
    cell, row, threads, variant, phase = k
    gap = 0
    n = 0
    m = re.search(r"_gap(\d+)(?:ms)?$", variant)
    if m:
        gap = int(m.group(1))
    m = re.search(r"n(\d+)", variant)
    if m:
        n = int(m.group(1))
    try:
        th = int(threads)
    except ValueError:
        th = 0
    return (cell_order.get(cell, 9), row_order.get(row, 9), th, n, gap, variant, phase_order.get(phase, 9))

for key in sorted(groups, key=sort_key):
    cell, row, threads, variant, phase = key
    g = groups[key]
    a_vals = g.get("a", [])
    b_vals = g.get("b", [])
    a, b = med(a_vals), med(b_vals)
    ratio_b = f"{b / a:.4f}" if (a not in (None, 0) and b is not None) else "-"
    per_round = []
    for rnd in sorted({k[-1] for k in rounds if k[:-1] == key}):
        rg = rounds[key + (rnd,)]
        ra, rb = med(rg.get("a", [])), med(rg.get("b", []))
        rr = f"{rb / ra:.4f}" if (ra not in (None, 0) and rb is not None) else "-"
        per_round.append(f"r{rnd}:{rr}")
        round_rows.append("\t".join([
            cell, row, threads, variant, phase, str(rnd),
            fmt(ra), fmt(rb), rr,
            str(len(rg.get("a", []))), str(len(rg.get("b", []))),
        ]))
    rep = meta[key].get("b") or meta[key].get("a")
    unit = rep["unit"]
    host = rep["host"]
    nproc = rep["nproc"]
    gmhz = []
    for r in rows:
        if r["cell"] != cell or r["row"] != row or r["threads"] != threads:
            continue
        b2, _, _, _ = parse_variant(r["variant"])
        if b2 != variant:
            continue
        if cell in ("qr", "gemm", "wakeup"):
            if r["kind"] != "raw":
                continue
            if cell == "qr" and row == "qr":
                ph = "first" if int(r["index"]) == 0 else "later"
                if ph != phase:
                    continue
        try:
            m = float(r["mhz"])
            if m > 0:
                gmhz.append(m)
        except ValueError:
            pass
    mhz = f"{med(gmhz):.1f}" if gmhz else "-"
    bin_sha_b = meta[key]["b"]["bin_sha"] if "b" in meta[key] else "-"
    a_extra = (meta[key].get("a") or {}).get("extra", "-")
    b_extra = (meta[key].get("b") or {}).get("extra", "-")
    summary.append("\t".join([
        cell, row, threads, variant, phase, unit,
        str(len(a_vals)), fmt(a), fmt(pct(a_vals, 5)), fmt(pct(a_vals, 95)),
        str(len(b_vals)), fmt(b), fmt(pct(b_vals, 5)), fmt(pct(b_vals, 95)),
        ratio_b,
        ",".join(per_round) or "-",
        host, mhz, nproc, bin_sha_b, a_extra, b_extra,
    ]))

with open(W / "summary.tsv", "w") as fh:
    fh.write("\n".join(summary) + "\n")
    fh.flush()
    os.fsync(fh.fileno())

with open(W / "summary.md", "w") as fh:
    fh.write("| cell | row | T | variant | phase | unit | n_A | A med | A p5 | A p95 | n_B | B med | B p5 | B p95 | B/A | rounds B/A |\n")
    fh.write("|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
    for line in summary[1:]:
        p = line.split("\t")
        fh.write("| " + " | ".join(p[:15] + [p[15]]) + " |\n")
    fh.flush()
    os.fsync(fh.fileno())

with open(W / "rounds.tsv", "w") as fh:
    fh.write("\n".join(round_rows) + "\n")
    fh.flush()
    os.fsync(fh.fileno())

print(
    f"harvested {len(rows)} rows into rows.tsv, {len(summary) - 1} summary rows into "
    f"summary.tsv/summary.md, {len(round_rows) - 1} round rows into rounds.tsv"
)
if mhzs:
    print(
        f"hosts={sorted(hosts)} nproc={sorted(nprocs)} "
        f"mhz median={med(mhzs):.1f} p5={pct(mhzs, 5):.1f} p95={pct(mhzs, 95):.1f} n={len(mhzs)}"
    )
