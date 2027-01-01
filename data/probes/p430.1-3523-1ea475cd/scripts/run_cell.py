#!/usr/bin/env python3
"""Run one tenferro-ops cpu_overhead_gate cell and record its rows.

Handles both the BEFORE harness (4611b2d6: ops SUMMARY length=N; contraction
SUMMARY length=2 plus T14 DECISION rows) and the AFTER harness (1ea475cd:
ops SUMMARY case=... length=N; contraction SUMMARY shape=... bare=... plus T14
DECISION rows). Every SUMMARY line is parsed; duplicates printed again after
DECISION are ignored. Each record file is flushed and fsynced.
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
import threading
import time


def fsync_path(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_fsync(path, text):
    with open(path, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def row_from_ops_case(case, n):
    if case == "neg_vs_strided":
        return f"neg n={n}", "neg", "neg_vs_strided", (60 if n == 4 else None)
    if case == "neg_vs_loop":
        return f"neg_vs_loop n={n}", "neg", "neg_vs_loop", None
    if case == "add_vs_loop":
        return f"add_vs_loop n={n}", "add", "add_vs_loop", None
    return f"{case} n={n}", case.split("_")[0], case, None


def parse_summary(line, suite):
    """Return dict with parsed row identity and SUMMARY fields, or None."""
    if not line.startswith("SUMMARY "):
        return None
    rest = line[len("SUMMARY "):]

    # BEFORE ops: SUMMARY length=4 reps=...
    m = re.match(r"^length=(\d+)\b(.*)$", rest)
    if m:
        n = int(m.group(1))
        fields = dict(re.findall(r"(\w+)=([^\s]+)", rest))
        if suite == "ops":
            row, kind, case, limit = row_from_ops_case("neg_vs_strided", n)
            return {
                "row": row, "kind": kind, "case": case, "shape": "",
                "bare": "", "n": str(n), "limit_ns": limit, "fields": fields,
            }
        # BEFORE contraction: SUMMARY length=2 ...
        fields = dict(re.findall(r"(\w+)=([^\s]+)", rest))
        return {
            "row": "matmul 2x2 bare=plan", "kind": "matmul", "case": "matmul",
            "shape": "2x2", "bare": "plan", "n": "2", "limit_ns": 60,
            "fields": fields,
        }

    # AFTER ops: SUMMARY case=... length=...
    m = re.match(r"^case=(\w+) length=(\d+)\b(.*)$", rest)
    if m:
        case, n = m.group(1), int(m.group(2))
        fields = dict(re.findall(r"(\w+)=([^\s]+)", rest))
        row, kind, case, limit = row_from_ops_case(case, n)
        return {
            "row": row, "kind": kind, "case": case, "shape": "",
            "bare": "", "n": str(n), "limit_ns": limit, "fields": fields,
        }

    # AFTER contraction gate shapes: SUMMARY shape=2x2 bare=plan ...
    m = re.match(r"^shape=(\S+) bare=(\S+)\b(.*)$", rest)
    if m:
        shape, bare = m.group(1), m.group(2)
        fields = dict(re.findall(r"(\w+)=([^\s]+)", rest))
        limit = 60 if (shape == "2x2" and bare == "plan") else None
        return {
            "row": f"matmul {shape} bare={bare}", "kind": "matmul",
            "case": "matmul", "shape": shape, "bare": bare, "n": "",
            "limit_ns": limit, "fields": fields,
        }

    # T14 DECISION rows: SUMMARY matmul m=... or SUMMARY dot_general ...
    if rest.startswith("matmul ") or rest.startswith("dot_general "):
        ident = rest.split(" reps=")[0]
        fields = dict(re.findall(r"(\w+)=([^\s]+)", rest))
        kind = ident.split(" ", 1)[0]
        return {
            "row": ident, "kind": kind, "case": kind, "shape": "",
            "bare": "", "n": "", "limit_ns": None, "fields": fields,
        }
    return None


def raw_key(line, suite):
    """Return row key for a RAW line, or None."""
    if not line.startswith("RAW "):
        return None
    rest = line[len("RAW "):]
    m = re.match(r"^case=(\w+) length=(\d+)\b", rest)
    if m:
        row, _, _, _ = row_from_ops_case(m.group(1), int(m.group(2)))
        return row
    m = re.match(r"^length=(\d+)\b", rest)
    if m:
        n = int(m.group(1))
        if suite == "ops":
            row, _, _, _ = row_from_ops_case("neg_vs_strided", n)
            return row
        return "matmul 2x2 bare=plan"
    m = re.match(r"^shape=(\S+) bare=(\S+)\b", rest)
    if m:
        return f"matmul {m.group(1)} bare={m.group(2)}"
    m = re.match(r"^(matmul .+?|dot_general .+?) block=", rest)
    if m:
        return m.group(1)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--measure-cpu", type=int, required=True)
    p.add_argument("--observer-cpu", type=int, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--side", required=True)
    p.add_argument("--suite", required=True, choices=("ops", "contraction"))
    p.add_argument("--round", required=True)
    p.add_argument("--launch", required=True)
    p.add_argument("--order", default="")
    p.add_argument("--job", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--nproc", required=True)
    p.add_argument("--nproc-all", required=True)
    p.add_argument("--governor", required=True)
    p.add_argument("--boost", required=True)
    p.add_argument("--scaling-max-freq", required=True)
    p.add_argument("--rustc", required=True)
    p.add_argument("--cargo", required=True)
    p.add_argument("--example-sha256", required=True)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    os.sched_setaffinity(0, {a.observer_cpu})
    freq_path = f"/sys/devices/system/cpu/cpu{a.measure_cpu}/cpufreq/scaling_cur_freq"
    samples = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                khz = int(open(freq_path).read().strip())
                samples.append((time.time(), khz))
            except Exception:
                pass
            time.sleep(0.001)

    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "BLIS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t_run = time.time()
    proc = subprocess.Popen(
        ["taskset", "-c", str(a.measure_cpu), a.binary],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    raw_path = os.path.join(a.out, "raw.log")
    summaries = {}
    raw_start = {}
    raw_end = {}
    with open(raw_path, "w") as raw:
        assert proc.stdout is not None
        for line in proc.stdout:
            t = time.time()
            line = line.rstrip("\n")
            raw.write(f"{t:.6f}\t{line}\n")
            raw.flush()
            if line == "DECISION":
                continue
            rk = raw_key(line, a.suite)
            if rk is not None:
                if rk not in raw_start:
                    raw_start[rk] = t
                raw_end[rk] = t
                continue
            parsed = parse_summary(line, a.suite)
            if not parsed:
                continue
            key = parsed["row"]
            if key in summaries:
                continue
            start = raw_start.get(key, t_run)
            end = raw_end.get(key, t)
            if end < start:
                end = t
            window = [(ts, khz) for ts, khz in samples if start <= ts <= end]
            if not window:
                window = [(ts, khz) for ts, khz in samples if t_run <= ts <= t]
            mhz = [khz / 1000.0 for _, khz in window]
            mhz_median = statistics.median(mhz) if mhz else float("nan")
            mhz_min = min(mhz) if mhz else float("nan")
            summaries[key] = {
                "parsed": parsed,
                "mhz_median": mhz_median,
                "mhz_min": mhz_min,
                "freq_samples": len(mhz),
            }
        raw.flush()
        os.fsync(raw.fileno())
    rc = proc.wait()
    stop.set()
    th.join(timeout=2.0)
    t_end = time.time()

    freq_text = "epoch_ms\tcpu%d_khz\n" % a.measure_cpu
    for ts, khz in samples:
        freq_text += f"{int(ts * 1000)}\t{khz}\n"
    write_fsync(os.path.join(a.out, "freq.txt"), freq_text)

    if rc != 0:
        print(f"ERROR: binary exited with rc={rc}", file=sys.stderr)
        raise SystemExit(rc)
    if not summaries:
        print("ERROR: no SUMMARY lines parsed", file=sys.stderr)
        raise SystemExit(1)

    cols = [
        "revision", "side", "round", "launch", "order", "job", "host",
        "nproc", "nproc_all", "governor", "boost", "scaling_max_freq",
        "rustc", "cargo", "example_sha256", "suite", "row", "kind", "case",
        "shape", "bare", "n", "threads", "baseline", "dtype", "reps", "blocks",
        "calls", "ours_median_ns", "bare_median_ns", "constant_median_ns",
        "diff_median_ns", "constant_diff_median_ns",
        "aa_median_abs_ns", "aa_limit_ns", "valid",
        "ours_alloc_per_call", "bare_alloc_per_call", "constant_alloc_per_call",
        "limit_ns", "gate", "mhz_median", "mhz_min", "freq_samples",
    ]
    kind_order = {"neg": 0, "add": 1, "matmul": 2, "dot_general": 3}
    rows = []
    for key in sorted(summaries, key=lambda k: (
            kind_order.get(summaries[k]["parsed"]["kind"], 9),
            summaries[k]["parsed"]["row"])):
        s = summaries[key]
        pr = s["parsed"]
        f = pr["fields"]
        row = {
            "revision": a.revision,
            "side": a.side,
            "round": a.round,
            "launch": a.launch,
            "order": a.order,
            "job": a.job,
            "host": a.host,
            "nproc": a.nproc,
            "nproc_all": a.nproc_all,
            "governor": a.governor,
            "boost": a.boost,
            "scaling_max_freq": a.scaling_max_freq,
            "rustc": a.rustc,
            "cargo": a.cargo,
            "example_sha256": a.example_sha256,
            "suite": a.suite,
            "row": pr["row"],
            "kind": pr["kind"],
            "case": pr["case"],
            "shape": pr["shape"],
            "bare": pr["bare"],
            "n": pr["n"],
            "threads": f.get("threads", ""),
            "baseline": f.get("baseline", ""),
            "dtype": f.get("dtype", ""),
            "reps": f.get("reps", ""),
            "blocks": f.get("blocks", ""),
            "calls": f.get("calls", ""),
            "ours_median_ns": f.get("ours_median_ns", ""),
            "bare_median_ns": f.get("bare_median_ns", ""),
            "constant_median_ns": f.get("constant_median_ns", ""),
            "diff_median_ns": f.get("diff_median_ns", ""),
            "constant_diff_median_ns": f.get("constant_diff_median_ns", ""),
            "aa_median_abs_ns": f.get("aa_median_abs_ns", ""),
            "aa_limit_ns": f.get("aa_limit_ns", ""),
            "valid": f.get("valid", ""),
            "ours_alloc_per_call": f.get("ours_alloc_per_call", ""),
            "bare_alloc_per_call": f.get("bare_alloc_per_call", ""),
            "constant_alloc_per_call": f.get("constant_alloc_per_call", ""),
            "limit_ns": "" if pr["limit_ns"] is None else str(pr["limit_ns"]),
            "gate": f.get("gate", ""),
            "mhz_median": f"{s['mhz_median']:.1f}" if s["mhz_median"] == s["mhz_median"] else "",
            "mhz_min": f"{s['mhz_min']:.1f}" if s["mhz_min"] == s["mhz_min"] else "",
            "freq_samples": str(s["freq_samples"]),
        }
        rows.append(row)

    for suffix, sep in (("tsv", "\t"), ("csv", ",")):
        text = sep.join(cols) + "\n"
        for row in rows:
            vals = [str(row[c]).replace(sep, " ") if sep in str(row[c]) else str(row[c]) for c in cols]
            text += sep.join(vals) + "\n"
        write_fsync(os.path.join(a.out, f"rows.{suffix}"), text)
    fsync_dir(a.out)

    print(f"run wall_s={t_end - t_run:.3f} rows={len(rows)}")
    for row in rows:
        print(f"ROW suite={row['suite']} row='{row['row']}' ours={row['ours_median_ns']} "
              f"bare={row['bare_median_ns']} diff={row['diff_median_ns']} "
              f"aa={row['aa_median_abs_ns']} limit={row['limit_ns']} valid={row['valid']} "
              f"gate={row['gate']} mhz={row['mhz_median']} min={row['mhz_min']} "
              f"samples={row['freq_samples']}")


if __name__ == "__main__":
    main()
