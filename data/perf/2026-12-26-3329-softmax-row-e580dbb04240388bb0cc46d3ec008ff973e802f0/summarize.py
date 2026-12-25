"""summarize.py <cell_dir> <revision> <threads> <job> <host> <nproc> <expected_rows> <side> <tag>

Writes rows.tsv and rows.csv in <cell_dir>.
One row per criterion case: full 40-hex revision first, median and IQR (ns per
iteration), active-only measured MHz of the pinned CPUs during Criterion's
[Collecting, Analyzing] window, host, nproc, and Slurm job id.
"""
import csv
import json
import pathlib
import re
import statistics
import sys

out = pathlib.Path(sys.argv[1])
revision, threads, job, host, nproc = sys.argv[2:7]
expected_rows = int(sys.argv[7])
side = sys.argv[8]
tag = sys.argv[9]
ncpu = int(threads)

# Active-only frequency samples on the pinned CPUs (cpu0 for 1T; cpu0..cpu7 for 8T).
# At each timestamp, take the max across the pinned CPUs (the active core(s)).
samples = []
for line in (out / "freq.txt").read_text().splitlines():
    f = line.split()
    if len(f) == 9:
        samples.append((float(f[0]), max(int(v) for v in f[1 : 1 + ncpu])))

window = {}
for line in (out / "bench.log").read_text().splitlines():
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
    mhz_med = statistics.median(khz) / 1000.0 if khz else 0.0
    mhz_min = min(khz) / 1000.0 if khz else 0.0
    rows.append(
        [
            revision,
            side,
            tag,
            threads,
            name,
            f"{median:.1f}",
            f"{q3 - q1:.1f}",
            f"{mhz_med:.1f}",
            f"{mhz_min:.1f}",
            str(len(khz)),
            host,
            nproc,
            job,
        ]
    )

rows.sort(key=lambda r: r[4])
header = [
    "revision",
    "side",
    "tag",
    "threads",
    "id",
    "median_ns",
    "iqr_ns",
    "mhz_median",
    "mhz_min",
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

low = sum(1 for r in rows if float(r[7]) < 2850.0)
print(f"rows={len(rows)} expected={expected_rows} rows_below_2850MHz={low}")
if len(rows) != expected_rows:
    sys.exit(f"expected {expected_rows} rows, got {len(rows)}")
