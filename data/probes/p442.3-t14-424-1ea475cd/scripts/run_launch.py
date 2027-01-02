#!/usr/bin/env python3
"""Run one cpu_overhead_gate launch for one suite and record rows + MHz.

Records the exact harness stdout in harness.log and a timestamped copy in
raw.log. Every unique SUMMARY row gets the median/minimum scaling_cur_freq
sampled every 1 ms on the observer CPU over the RAW block window of that row.
rows.tsv has one line per unique SUMMARY row (tab separated, summary last).
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
import threading
import time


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


def raw_key(suite, line):
    if not line.startswith("RAW "):
        return None
    rest = line[len("RAW "):]
    if suite == "fft":
        m = re.match(r"^length=(\d+) block=\d+\b", rest)
        return f"length={m.group(1)}" if m else None
    if suite == "ops":
        m = re.match(r"^case=(\w+) length=(\d+) block=\d+\b", rest)
        return f"case={m.group(1)} length={m.group(2)}" if m else None
    if suite == "linalg":
        m = re.match(r"^(.*?) block=\d+\b", rest)
        return m.group(1) if m else None
    if suite == "contraction":
        m = re.match(r"^(shape=\S+ bare=\S+|matmul .*?|dot_general .*?) block=\d+\b", rest)
        return m.group(1) if m else None
    return None


def summary_key(suite, line):
    if not line.startswith("SUMMARY "):
        return None
    rest = line[len("SUMMARY "):]
    if suite == "fft":
        m = re.match(r"^length=(\d+)\b", rest)
        return f"length={m.group(1)}" if m else None
    if suite == "ops":
        m = re.match(r"^case=(\w+) length=(\d+)\b", rest)
        return f"case={m.group(1)} length={m.group(2)}" if m else None
    if suite == "linalg":
        return rest.split(" calls=")[0]
    if suite == "contraction":
        if rest.startswith("shape="):
            m = re.match(r"^(shape=\S+ bare=\S+)\b", rest)
            return m.group(1) if m else None
        if rest.startswith("matmul ") or rest.startswith("dot_general "):
            return rest.split(" reps=")[0]
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--suite", required=True, choices=("fft", "ops", "linalg", "contraction"))
    p.add_argument("--out", required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--observer-cpu", type=int, required=True)
    p.add_argument("--launch", required=True)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    os.sched_setaffinity(0, {a.observer_cpu})
    cpu0 = a.pin.split("-")[0]
    freq_path = f"/sys/devices/system/cpu/cpu{cpu0}/cpufreq/scaling_cur_freq"
    samples = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                with open(freq_path) as fh:
                    khz = int(fh.read().strip())
                samples.append((time.time(), khz))
            except Exception:
                pass
            time.sleep(0.001)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t_run = time.time()
    cmd = ["taskset", "-c", a.pin, a.binary]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    raw_start = {}
    raw_end = {}
    summaries = {}
    order = []
    raw_path = os.path.join(a.out, "raw.log")
    harness_path = os.path.join(a.out, "harness.log")
    with open(raw_path, "w") as raw, open(harness_path, "w") as harness:
        assert proc.stdout is not None
        for line in proc.stdout:
            t = time.time()
            line = line.rstrip("\n")
            raw.write(f"{t:.6f}\t{line}\n")
            raw.flush()
            harness.write(line + "\n")
            harness.flush()
            rk = raw_key(a.suite, line)
            if rk is not None:
                if rk not in raw_start:
                    raw_start[rk] = t
                raw_end[rk] = t
                continue
            sk = summary_key(a.suite, line)
            if sk is None or sk in summaries:
                continue
            start = raw_start.get(sk, t_run)
            end = raw_end.get(sk, t)
            if end < start:
                end = t
            window = [khz for ts, khz in samples if start <= ts <= end]
            if not window:
                window = [khz for ts, khz in samples if t_run <= ts <= t]
            mhz = [khz / 1000.0 for khz in window]
            summaries[sk] = {
                "summary": line,
                "mhz_median": statistics.median(mhz) if mhz else float("nan"),
                "mhz_min": min(mhz) if mhz else float("nan"),
                "mhz_p5": percentile(mhz, 5),
                "mhz_p95": percentile(mhz, 95),
                "freq_samples": len(mhz),
            }
            order.append(sk)
        raw.flush()
        harness.flush()
        os.fsync(raw.fileno())
        os.fsync(harness.fileno())
    rc = proc.wait()
    stop.set()
    th.join(timeout=2.0)
    with open(os.path.join(a.out, "freq.txt"), "w") as fh:
        for ts, khz in samples:
            fh.write(f"{int(ts * 1000)}\t{khz}\n")

    rows_path = os.path.join(a.out, "rows.tsv")
    with open(rows_path, "w") as fh:
        fh.write("suite\trow_key\tmhz_median\tmhz_min\tmhz_p5\tmhz_p95\tfreq_samples\tsummary\n")
        for key in order:
            r = summaries[key]
            fh.write("\t".join([
                a.suite, key,
                f"{r['mhz_median']:.1f}", f"{r['mhz_min']:.1f}",
                f"{r['mhz_p5']:.1f}", f"{r['mhz_p95']:.1f}",
                str(r["freq_samples"]), r["summary"],
            ]) + "\n")
        fh.flush()
        os.fsync(fh.fileno())

    print(f"LAUNCH_DONE suite={a.suite} launch={a.launch} rows={len(order)} rc={rc} "
          f"mhz_median_all={statistics.median([r['mhz_median'] for r in summaries.values()]) if summaries else 'nan'}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
