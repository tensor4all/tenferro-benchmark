"""summarize.py <cell_dir> <revision> <threads> <job> <host> <nproc> <expected_rows> <side> <round>

Writes rows.tsv and rows.csv in <cell_dir>.
One row per FFT length n (4, 64, 1024) from the harness SUMMARY lines: paired
overhead (median of the 30 paired block differences), per-call allocation
counts, active-only measured MHz of the pinned CPU during that length's window,
host, nproc, nproc --all, governor, boost, and Slurm job id.
"""
import csv
import pathlib
import re
import statistics
import sys

out = pathlib.Path(sys.argv[1])
revision, threads, job, host, nproc = sys.argv[2:7]
expected_rows = int(sys.argv[7])
side = sys.argv[8]
round_tag = sys.argv[9]
ncpu = int(threads)

meta = (out / "meta.txt").read_text()
m = re.search(r"\bnproc_all=(\S+)", meta, re.M)
nproc_all = m.group(1) if m else ""
m = re.search(r"governor=(\S+)", meta)
governor = m.group(1) if m else ""
m = re.search(r"\bboost=(\d+)", meta)
boost = m.group(1) if m else ""
m = re.search(r"^revision=(\S+)", meta, re.M)
row_revision = m.group(1) if m else revision

# Active-only frequency samples of the measured pinned CPU (cpu0).
samples = []
for line in (out / "freq.txt").read_text().splitlines():
    f = line.split()
    if len(f) == 9:
        samples.append((float(f[0]), int(f[1])))

# Timestamped harness output.
raw_lines = []
for line in (out / "raw.log").read_text().splitlines():
    ts, sep, text = line.partition("\t")
    if sep:
        raw_lines.append((float(ts), text))

rows = []
for n in (4, 64, 1024):
    summary = None
    for ts, text in raw_lines:
        if text.startswith(f"SUMMARY length={n} "):
            summary = text
            break
    if summary is None:
        sys.exit(f"missing SUMMARY for length={n}")
    fields = dict(tok.split("=", 1) for tok in summary.split()[1:] if "=" in tok)
    window_ts = [ts for ts, text in raw_lines if text.startswith(f"RAW length={n} ")]
    if window_ts:
        lo, hi = min(window_ts), max(window_ts)
        khz = [k for t, k in samples if lo <= t <= hi]
    else:
        khz = []
    mhz_med = statistics.median(khz) / 1000.0 if khz else 0.0
    mhz_min = min(khz) / 1000.0 if khz else 0.0
    rows.append(
        [
            row_revision,
            side,
            round_tag,
            threads,
            str(n),
            fields.get("reps", ""),
            fields.get("blocks", ""),
            fields.get("ours_median_ns", ""),
            fields.get("bare_median_ns", ""),
            fields.get("diff_median_ns", ""),
            fields.get("aa_median_abs_ns", ""),
            fields.get("aa_limit_ns", ""),
            fields.get("valid", ""),
            fields.get("ours_alloc_per_call", ""),
            fields.get("bare_alloc_per_call", ""),
            fields.get("gate", ""),
            f"{mhz_med:.1f}",
            f"{mhz_min:.1f}",
            str(len(khz)),
            host,
            nproc,
            nproc_all,
            governor,
            boost,
            job,
        ]
    )

header = [
    "revision",
    "side",
    "round",
    "threads",
    "n",
    "reps",
    "blocks",
    "ours_median_ns",
    "bare_median_ns",
    "diff_median_ns",
    "aa_median_abs_ns",
    "aa_limit_ns",
    "valid",
    "ours_alloc_per_call",
    "bare_alloc_per_call",
    "gate",
    "mhz_median",
    "mhz_min",
    "freq_samples",
    "host",
    "nproc",
    "nproc_all",
    "governor",
    "boost",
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

low = sum(1 for r in rows if float(r[16]) < 2850.0)
print(f"rows={len(rows)} expected={expected_rows} rows_below_2850MHz={low}")
if len(rows) != expected_rows:
    sys.exit(f"expected {expected_rows} rows, got {len(rows)}")
