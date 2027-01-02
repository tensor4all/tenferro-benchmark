#!/usr/bin/env python3
"""Run one tenferro-ops cpu_overhead_gate binary and record its rows.

Handles the five ops suites (reduce, indexing, structural, softmax, norm) and
contraction. Plain environment: the six thread-limit variables stay as
inherited (expected UNSET) and are recorded in every row. Each row's CPU
frequency window is taken from the RAW start/end timestamps of that row while
scaling_cur_freq is sampled every 1 ms on the observer CPU.
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
import threading
import time

MAIN_CASE = {
    "reduce": "sum",
    "indexing": "slice_step2",
    "structural": "reshape",
    "softmax": "softmax",
    "norm": "layer_norm",
}
OP_NAME = {
    "reduce": "Reduce",
    "indexing": "Slice",
    "structural": "Reshape",
    "softmax": "Softmax",
    "norm": "Norm",
    "contraction": "MatMul",
}
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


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


def percentile(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * p / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def parse_summary(line, suite):
    if not line.startswith("SUMMARY "):
        return None
    rest = line[len("SUMMARY "):]
    if suite == "contraction":
        m = re.match(r"^shape=(\S+) bare=(\S+)\b(.*)$", rest)
        if m:
            shape, bare = m.group(1), m.group(2)
            fields = dict(re.findall(r"(\w+)=([^\s]+)", rest))
            limit = 60 if (shape == "2x2" and bare == "plan") else None
            return {
                "row": f"matmul {shape} bare={bare}",
                "op": "MatMul",
                "case": "matmul",
                "shape": shape,
                "bare": bare,
                "n": "",
                "limit_ns": limit,
                "fields": fields,
            }
        m = re.match(r"^length=(\d+)\b(.*)$", rest)
        if m:
            n = int(m.group(1))
            fields = dict(re.findall(r"(\w+)=([^\s]+)", rest))
            return {
                "row": "matmul 2x2 bare=plan",
                "op": "MatMul",
                "case": "matmul",
                "shape": "2x2",
                "bare": "plan",
                "n": "",
                "limit_ns": 60 if n == 2 else None,
                "fields": fields,
            }
        return None

    m = re.match(r"^case=(\w+) length=(\d+)\b(.*)$", rest)
    if not m:
        return None
    case, n = m.group(1), int(m.group(2))
    fields = dict(re.findall(r"(\w+)=([^\s]+)", rest))
    limit = 60 if (MAIN_CASE.get(suite) == case and n == 4) else None
    return {
        "row": f"{suite} {case} n={n}",
        "op": OP_NAME.get(suite, suite),
        "case": case,
        "shape": "",
        "bare": "",
        "n": str(n),
        "limit_ns": limit,
        "fields": fields,
    }


def raw_key(line, suite):
    if not line.startswith("RAW "):
        return None
    rest = line[len("RAW "):]
    if suite == "contraction":
        m = re.match(r"^shape=(\S+) bare=(\S+)\b", rest)
        if m:
            return f"matmul {m.group(1)} bare={m.group(2)}"
        m = re.match(r"^length=(\d+)\b", rest)
        if m:
            return "matmul 2x2 bare=plan"
        return None
    m = re.match(r"^case=(\w+) length=(\d+)\b", rest)
    if not m:
        return None
    return f"{suite} {m.group(1)} n={int(m.group(2))}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", required=True,
                   choices=("reduce", "indexing", "structural", "softmax", "norm", "contraction"))
    p.add_argument("--measure-cpus", required=True)
    p.add_argument("--observer-cpu", type=int, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--side", required=True)
    p.add_argument("--round", required=True)
    p.add_argument("--launch", required=True)
    p.add_argument("--order", default="")
    p.add_argument("--job", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--nproc", required=True)
    p.add_argument("--nproc-all", required=True)
    p.add_argument("--cpus-allowed-list", required=True)
    p.add_argument("--governor", required=True)
    p.add_argument("--boost", required=True)
    p.add_argument("--scaling-max-freq", required=True)
    p.add_argument("--rustc", required=True)
    p.add_argument("--cargo", required=True)
    p.add_argument("--example-sha256", required=True)
    p.add_argument("--binary-sha256", required=True)
    p.add_argument("--command", required=True)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    os.sched_setaffinity(0, {a.observer_cpu})
    freq_cpu = int(a.measure_cpus.split("-")[0])
    freq_path = f"/sys/devices/system/cpu/cpu{freq_cpu}/cpufreq/scaling_cur_freq"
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
    thread_env = {k: ("SET=" + env[k]) if k in env else "UNSET" for k in THREAD_VARS}

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t_run = time.time()
    proc = subprocess.Popen(
        ["taskset", "-c", a.measure_cpus, a.binary],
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
            window = [khz for ts, khz in samples if start <= ts <= end]
            if not window:
                window = [khz for ts, khz in samples if t_run <= ts <= t]
            mhz = [khz / 1000.0 for khz in window]
            summaries[key] = {
                "parsed": parsed,
                "mhz_median": statistics.median(mhz) if mhz else float("nan"),
                "mhz_p5": percentile(mhz, 5),
                "mhz_p95": percentile(mhz, 95),
                "mhz_min": min(mhz) if mhz else float("nan"),
                "freq_samples": len(mhz),
            }
        raw.flush()
        os.fsync(raw.fileno())
    rc = proc.wait()
    stop.set()
    th.join(timeout=2.0)
    t_end = time.time()

    freq_text = "epoch_ms\tcpu%s_khz\n" % a.measure_cpus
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
        "revision", "side", "revision_role", "round", "launch", "order", "job",
        "host", "nproc", "nproc_all", "cpus_allowed_list", "measured_cpus",
        "observer_cpu", "pin", "command", "binary_sha256", "example_sha256",
        "rustc", "cargo", "governor", "boost", "scaling_max_freq",
    ] + list(THREAD_VARS) + [
        "suite", "op", "case", "n", "row", "shape", "bare", "reps", "blocks", "calls",
        "ours_median_ns", "bare_median_ns", "diff_median_ns",
        "aa_median_abs_ns", "aa_limit_ns", "valid",
        "ours_alloc_per_call", "bare_alloc_per_call", "limit_ns", "gate",
        "mhz_median", "mhz_p5", "mhz_p95", "mhz_min", "freq_samples",
    ]
    rows = []
    for key in sorted(summaries, key=lambda k: (
            summaries[k]["parsed"]["case"],
            int(summaries[k]["parsed"]["n"] or 0),
            summaries[k]["parsed"]["row"])):
        s = summaries[key]
        pr = s["parsed"]
        f = pr["fields"]
        row = {
            "revision": a.revision,
            "side": a.side,
            "revision_role": "",
            "round": a.round,
            "launch": a.launch,
            "order": a.order,
            "job": a.job,
            "host": a.host,
            "nproc": a.nproc,
            "nproc_all": a.nproc_all,
            "cpus_allowed_list": a.cpus_allowed_list,
            "measured_cpus": a.measure_cpus,
            "observer_cpu": str(a.observer_cpu),
            "pin": f"taskset -c {a.measure_cpus}",
            "command": a.command,
            "binary_sha256": a.binary_sha256,
            "example_sha256": a.example_sha256,
            "rustc": a.rustc,
            "cargo": a.cargo,
            "governor": a.governor,
            "boost": a.boost,
            "scaling_max_freq": a.scaling_max_freq,
            "suite": a.suite,
            "op": pr["op"],
            "case": pr["case"],
            "n": pr["n"],
            "row": pr["row"],
            "shape": pr["shape"],
            "bare": pr["bare"],
            "reps": f.get("reps", ""),
            "blocks": f.get("blocks", ""),
            "calls": f.get("calls", ""),
            "ours_median_ns": f.get("ours_median_ns", ""),
            "bare_median_ns": f.get("bare_median_ns", ""),
            "diff_median_ns": f.get("diff_median_ns", ""),
            "aa_median_abs_ns": f.get("aa_median_abs_ns", ""),
            "aa_limit_ns": f.get("aa_limit_ns", ""),
            "valid": f.get("valid", ""),
            "ours_alloc_per_call": f.get("ours_alloc_per_call", ""),
            "bare_alloc_per_call": f.get("bare_alloc_per_call", ""),
            "limit_ns": "" if pr["limit_ns"] is None else str(pr["limit_ns"]),
            "gate": f.get("gate", ""),
            "mhz_median": f"{s['mhz_median']:.1f}" if s["mhz_median"] == s["mhz_median"] else "",
            "mhz_p5": f"{s['mhz_p5']:.1f}" if s["mhz_p5"] == s["mhz_p5"] else "",
            "mhz_p95": f"{s['mhz_p95']:.1f}" if s["mhz_p95"] == s["mhz_p95"] else "",
            "mhz_min": f"{s['mhz_min']:.1f}" if s["mhz_min"] == s["mhz_min"] else "",
            "freq_samples": str(s["freq_samples"]),
        }
        row.update(thread_env)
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
              f"gate={row['gate']} mhz={row['mhz_median']}/{row['mhz_p5']}-{row['mhz_p95']} "
              f"samples={row['freq_samples']}")


if __name__ == "__main__":
    main()
