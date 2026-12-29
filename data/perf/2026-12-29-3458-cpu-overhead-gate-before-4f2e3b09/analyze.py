"""analyze.py <record_dir>

Aggregate the per-cell rows.tsv files into <record_dir>/rows.{tsv,csv} and
print the markdown summary table.
"""
import csv
import pathlib
import sys

record = pathlib.Path(sys.argv[1])
files = sorted(record.glob("results/*/rows.tsv"))
if not files:
    sys.exit("no results/*/rows.tsv found")

header = None
rows = []
for path in files:
    lines = path.read_text().splitlines()
    if header is None:
        header = lines[0].split("\t")
    rows.extend(line.split("\t") for line in lines[1:])

rows.sort(key=lambda r: (int(r[header.index("n")]), r[header.index("round")], r[header.index("job")]))
with (record / "rows.tsv").open("w", newline="") as fh:
    fh.write("\t".join(header) + "\n")
    for r in rows:
        fh.write("\t".join(r) + "\n")
with (record / "rows.csv").open("w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(header)
    writer.writerows(rows)

print(f"rows={len(rows)}")
print(
    "| round | n | ours med ns | bare med ns | paired diff ns | A/A med abs ns | "
    "allocs ours/bare | MHz med/min | gate | job |"
)
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
idx = {name: i for i, name in enumerate(header)}
for r in rows:
    print(
        f"| {r[idx['round']]} | {r[idx['n']]} | {float(r[idx['ours_median_ns']]):.2f} | "
        f"{float(r[idx['bare_median_ns']]):.2f} | {float(r[idx['diff_median_ns']]):.2f} | "
        f"{float(r[idx['aa_median_abs_ns']]):.2f} | "
        f"{r[idx['ours_alloc_per_call']]}/{r[idx['bare_alloc_per_call']]} | "
        f"{r[idx['mhz_median']]}/{r[idx['mhz_min']]} | {r[idx['gate']]} | {r[idx['job']]} |"
    )
