#!/usr/bin/env python3
"""Run one tenferro-ops cpu_overhead_gate cell and record its rows."""
import argparse
import os
import re
import statistics
import subprocess
import sys
import threading
import time


def parse_summary(line, suite):
    """SUMMARY length=4 reps=2000 blocks=30 ... (one row per length)."""
    m = re.match(r"^SUMMARY length=(\d+)\b(.*)$", line)
    if not m:
        return None
    n = int(m.group(1))
    fields = dict(re.findall(r"(\w+)=([^\s]+)", m.group(2)))
    if suite == "ops":
        kind = "neg"
        limit_ns = "60" if n == 4 else ""
    else:
        kind = "matmul"
        limit_ns = "60" if n == 2 else ""
    row = f"{kind} n={n}"
    return {
        "key": row,
        "suite": suite,
        "row": row,
        "kind": kind,
        "n": str(n),
        "reps": fields.get("reps", ""),
        "blocks": fields.get("blocks", ""),
        "calls": "",
        "ours_median_ns": fields.get("ours_median_ns", ""),
        "bare_median_ns": fields.get("bare_median_ns", ""),
        "constant_median_ns": fields.get("constant_median_ns", ""),
        "diff_median_ns": fields.get("diff_median_ns", ""),
        "constant_diff_median_ns": fields.get("constant_diff_median_ns", ""),
        "aa_median_abs_ns": fields.get("aa_median_abs_ns", ""),
        "aa_limit_ns": fields.get("aa_limit_ns", ""),
        "valid": fields.get("valid", ""),
        "ours_alloc_per_call": fields.get("ours_alloc_per_call", ""),
        "bare_alloc_per_call": fields.get("bare_alloc_per_call", ""),
        "constant_alloc_per_call": fields.get("constant_alloc_per_call", ""),
        "limit_ns": limit_ns,
        "gate": fields.get("gate", ""),
    }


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
    with open(raw_path, "w") as raw:
        assert proc.stdout is not None
        for line in proc.stdout:
            t = time.time()
            line = line.rstrip("\n")
            raw.write(f"{t:.6f}\t{line}\n")
            raw.flush()
            if line == "DECISION":
                continue
            m = re.match(r"^RAW length=(\d+)\b", line)
            if m:
                n = int(m.group(1))
                kind = "neg" if a.suite == "ops" else "matmul"
                key = f"{kind} n={n}"
                if key not in raw_start:
                    raw_start[key] = t
                continue
            if line.startswith("SUMMARY "):
                parsed = parse_summary(line, a.suite)
                if not parsed or parsed["key"] in summaries:
                    continue
                key = parsed["key"]
                start = raw_start.get(key, t_run)
                window = [(ts, khz) for ts, khz in samples if start <= ts <= t]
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
    rc = proc.wait()
    stop.set()
    th.join(timeout=2.0)
    t_end = time.time()

    with open(os.path.join(a.out, "freq.txt"), "w") as fh:
        fh.write(f"epoch_ms\tcpu{a.measure_cpu}_khz\n")
        for ts, khz in samples:
            fh.write(f"{int(ts * 1000)}\t{khz}\n")

    if rc != 0:
        print(f"ERROR: binary exited with rc={rc}", file=sys.stderr)
        raise SystemExit(rc)
    if not summaries:
        print("ERROR: no SUMMARY lines parsed", file=sys.stderr)
        raise SystemExit(1)

    cols = [
        "revision", "side", "round", "job", "host", "nproc", "nproc_all",
        "governor", "boost", "scaling_max_freq", "rustc", "cargo",
        "example_sha256", "suite", "row", "kind", "n", "reps", "blocks", "calls",
        "ours_median_ns", "bare_median_ns", "constant_median_ns",
        "diff_median_ns", "constant_diff_median_ns",
        "aa_median_abs_ns", "aa_limit_ns", "valid",
        "ours_alloc_per_call", "bare_alloc_per_call", "constant_alloc_per_call",
        "limit_ns", "gate", "mhz_median", "mhz_min", "freq_samples",
    ]
    kind_order = {"neg": 0, "matmul": 1}
    rows = []
    for key in sorted(summaries, key=lambda k: (kind_order.get(summaries[k]["parsed"]["kind"], 9),
                                                int(summaries[k]["parsed"]["n"]))):
        s = summaries[key]
        f = s["parsed"]
        row = {
            "revision": a.revision,
            "side": a.side,
            "round": a.round,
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
            "suite": f["suite"],
            "row": f["row"],
            "kind": f["kind"],
            "n": f["n"],
            "reps": f["reps"],
            "blocks": f["blocks"],
            "calls": f["calls"],
            "ours_median_ns": f["ours_median_ns"],
            "bare_median_ns": f["bare_median_ns"],
            "constant_median_ns": f["constant_median_ns"],
            "diff_median_ns": f["diff_median_ns"],
            "constant_diff_median_ns": f["constant_diff_median_ns"],
            "aa_median_abs_ns": f["aa_median_abs_ns"],
            "aa_limit_ns": f["aa_limit_ns"],
            "valid": f["valid"],
            "ours_alloc_per_call": f["ours_alloc_per_call"],
            "bare_alloc_per_call": f["bare_alloc_per_call"],
            "constant_alloc_per_call": f["constant_alloc_per_call"],
            "limit_ns": f["limit_ns"],
            "gate": f["gate"],
            "mhz_median": f"{s['mhz_median']:.1f}" if s["mhz_median"] == s["mhz_median"] else "",
            "mhz_min": f"{s['mhz_min']:.1f}" if s["mhz_min"] == s["mhz_min"] else "",
            "freq_samples": str(s["freq_samples"]),
        }
        rows.append(row)

    for suffix, sep in (("tsv", "\t"), ("csv", ",")):
        with open(os.path.join(a.out, f"rows.{suffix}"), "w") as fh:
            fh.write(sep.join(cols) + "\n")
            for row in rows:
                vals = [row[c].replace(sep, " ") if sep in row[c] else row[c] for c in cols]
                fh.write(sep.join(vals) + "\n")

    print(f"run wall_s={t_end - t_run:.3f} rows={len(rows)}")
    for row in rows:
        print(f"ROW suite={row['suite']} row='{row['row']}' ours={row['ours_median_ns']} "
              f"bare={row['bare_median_ns']} diff={row['diff_median_ns']} "
              f"aa={row['aa_median_abs_ns']} limit={row['limit_ns']} valid={row['valid']} "
              f"gate={row['gate']} mhz={row['mhz_median']} min={row['mhz_min']} "
              f"samples={row['freq_samples']}")


if __name__ == "__main__":
    main()
