"""summarize.py <cell dir> <revision> <threads> <job> <host> <nproc> -> rows.tsv + rows.csv.

One row per criterion case: median and IQR (ns per iteration) and the measured
kHz of the pinned CPUs while that case was being sampled.
"""
import csv
import json
import pathlib
import re
import statistics
import sys

out = pathlib.Path(sys.argv[1])
revision, threads, job, host, nproc = sys.argv[2:7]
ncpu = int(threads)
samples = []
for line in (out / "freq.txt").read_text().split("\n"):
    f = line.split()
    if len(f) == 9:
        # The busiest of the pinned CPUs stands for the active sample.
        samples.append((float(f[0]), max(int(v) for v in f[1 : 1 + ncpu])))

window = {}
for line in (out / "bench.log").read_text().split("\n"):
    ts, _, text = line.partition("\t")
    m = re.match(r"Benchmarking (\S+): Collecting", text)
    if m:
        window[m.group(1)] = [float(ts), None]
    m = re.match(r"Benchmarking (\S+): Analyzing", text)
    if m and m.group(1) in window:
        window[m.group(1)][1] = float(ts)

rows = []
for est in out.glob("criterion/**/new/estimates.json"):
    name = json.loads((est.parent / "benchmark.json").read_text())["full_id"]
    median = json.loads(est.read_text())["median"]["point_estimate"]
    sample = json.loads((est.parent / "sample.json").read_text())
    per_iter = [t / n for t, n in zip(sample["times"], sample["iters"])]
    q1, _, q3 = statistics.quantiles(per_iter, n=4, method="inclusive")
    lo, hi = window.get(name, [None, None])
    khz = [k for t, k in samples if lo is not None and hi is not None and lo <= t <= hi]
    rows.append(
        [
            revision,
            threads,
            name,
            f"{median:.1f}",
            f"{q3 - q1:.1f}",
            str(int(statistics.median(khz)) if khz else 0),
            str(min(khz) if khz else 0),
            str(len(khz)),
            host,
            nproc,
            job,
        ]
    )

rows.sort(key=lambda r: r[2])
header = [
    "revision",
    "threads",
    "id",
    "median_ns",
    "iqr_ns",
    "khz_median",
    "khz_min",
    "freq_samples",
    "host",
    "nproc",
    "job",
]
with (out / "rows.tsv").open("w", newline="") as fh:
    fh.write("\t".join(header) + "\n")
    for r in rows:
        fh.write("\t".join(r) + "\n")
with (out / "rows.csv").open("w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(header)
    writer.writerows(rows)

low = sum(1 for r in rows if int(r[5]) < 2_850_000)
print(f"rows={len(rows)} rows_below_2850000kHz={low}")
if len(rows) != 96:
    sys.exit(f"expected 96 rows, got {len(rows)}")
