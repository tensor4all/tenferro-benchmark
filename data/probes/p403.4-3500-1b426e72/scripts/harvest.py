#!/usr/bin/env python3
"""Harvest the p403.4 evo2 cpu_overhead_gate rows from results/*/rows.tsv.

Pins:
  BEFORE = pr_previous_head  437bf9445ff8e20e4b43e5472e6d149142c85a69
  AFTER  = pr_head           1b426e72cb051c60ce54fc140260c2ec1cdd2e23

Suite sources (sha256 per pin; both unchanged between BEFORE and AFTER):
  fft    crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs
         a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813
  linalg crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs
         0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2

Writes rows.tsv, rows.csv and table.md in the campaign folder (or argv[1]).
The ten-launch linalg arm summaries under results/launches-10660/ are
summarised in table.md from summary-arms.tsv.
"""
import csv
import pathlib
import sys

D = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent)

ROLES = {
    "pr_previous_head": ("BEFORE", "437bf9445ff8e20e4b43e5472e6d149142c85a69"),
    "pr_head": ("AFTER", "1b426e72cb051c60ce54fc140260c2ec1cdd2e23"),
}
REV_TO_ROLE = {rev: role for role, (_, rev) in ROLES.items()}
SIDE_ORDER = {"BEFORE": 0, "AFTER": 1}
SUITE_ORDER = {"fft": 0, "linalg": 1}
KIND_ORDER = {"fft": 0, "svd": 1, "cholesky": 2}

SUITE_SHAS = [
    ("fft", "crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs",
     {"BEFORE": "a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813",
      "AFTER": "a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813"}),
    ("linalg", "crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs",
     {"BEFORE": "0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2",
      "AFTER": "0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2"}),
]


def read_meta(path):
    meta = {}
    if not path.exists():
        return meta
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k.strip()] = v.strip()
    return meta


def infer_role(revision, meta):
    role = meta.get("revision_role")
    if role is None:
        role = REV_TO_ROLE.get(revision)
        if role is None:
            raise SystemExit(f"ERROR: unknown revision {revision!r} and no revision_role in meta.txt")
    if role not in ROLES:
        raise SystemExit(f"ERROR: unknown revision_role {role!r}")
    expected_rev = ROLES[role][1]
    if revision and revision != expected_rev:
        raise SystemExit(
            f"ERROR: revision_role={role} expects {expected_rev}, got {revision!r}"
        )
    return role


rows = []
header = None
missing_meta = []
for p in sorted((D / "results").glob("*/rows.tsv")):
    meta = read_meta(p.parent / "meta.txt")
    if not meta:
        missing_meta.append(p.parent.name)
    with p.open() as fh:
        r = list(csv.DictReader(fh, delimiter="\t"))
    if not r:
        continue
    cols = list(r[0].keys())
    if header is None:
        header = cols
        if "revision_role" not in header:
            header = header[: header.index("side") + 1] + ["revision_role"] + header[header.index("side") + 1 :]
    for row in r:
        role = infer_role(row.get("revision", ""), meta)
        side_label, rev = ROLES[role]
        row = dict(row)
        row["side"] = side_label.lower()
        row["revision"] = rev
        row["revision_role"] = role
        rows.append(row)

if missing_meta:
    print(
        "note: no meta.txt in " + ", ".join(missing_meta) + "; role inferred from revision",
        file=sys.stderr,
    )

rows.sort(key=lambda r: (
    SIDE_ORDER.get(r["side"].upper(), 99),
    r.get("round", ""),
    SUITE_ORDER.get(r.get("suite", ""), 9),
    KIND_ORDER.get(r.get("kind", ""), 9),
    int(r.get("n", "0") or 0),
    r.get("job", ""),
))

pins = [
    f"BEFORE (pr_previous_head): {ROLES['pr_previous_head'][1]}",
    f"AFTER  (pr_head):          {ROLES['pr_head'][1]}",
    "",
    "Suite source sha256 per pin:",
]
for suite, rel, shas in SUITE_SHAS:
    pins.append(f"- {suite}: `{rel}`")
    pins.append(f"  - BEFORE: {shas['BEFORE']}")
    pins.append(f"  - AFTER:  {shas['AFTER']}")
lines = list(pins) + [""]

if header:
    with (D / "rows.tsv").open("w", newline="") as fh:
        fh.write("\t".join(header) + "\n")
        for r in rows:
            fh.write("\t".join(r.get(c, "") for c in header) + "\n")
    with (D / "rows.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    lines += [
        "Gates: FFT n=4 diff <= 60 ns; SVD n=2 diff <= 200 ns; Cholesky n=2 diff <= 60 ns;",
        "A/A control valid when <= max(5 ns, 10% of bare median). Other rows report only.",
        "",
    ]

    for suite in ("fft", "linalg"):
        srows = [r for r in rows if r.get("suite") == suite]
        if not srows:
            continue
        lines += [f"### {suite.upper()} suite", ""]
        lines += [
            "| side | role | round | row | job | ours ns | bare ns | diff ns | A/A abs (limit) | valid | allocs ours/bare | MHz med/min | limit ns | gate |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |",
        ]
        for r in srows:
            lines.append(
                f"| {r['side'].upper()} | {r['revision_role']} | {r['round']} | {r.get('row', '')} | "
                f"{r['job']} | {r['ours_median_ns']} | {r['bare_median_ns']} | "
                f"{r['diff_median_ns']} | {r['aa_median_abs_ns']} ({r['aa_limit_ns']}) | "
                f"{r['valid']} | {r['ours_alloc_per_call']}/{r['bare_alloc_per_call']} | "
                f"{r['mhz_median']}/{r['mhz_min']} | {r.get('limit_ns', '')} | {r['gate']} |"
            )
        lines.append("")

    # pair BEFORE/AFTER FFT rows by (round, n)
    sides = {}
    for r in rows:
        if r.get("suite") == "fft":
            sides[(r["side"].upper(), r["round"], r["n"])] = r
    pair_keys = sorted(
        {(r["round"], r["n"]) for r in rows if r.get("suite") == "fft"},
        key=lambda k: (k[0], int(k[1])),
    )
    ratio_lines = [
        "Ratio = AFTER / BEFORE on diff_median_ns (ours - bare overhead); < 1 means AFTER has lower overhead (gain).",
        "| round | n | BEFORE diff ns | AFTER diff ns | ratio after/before |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for rnd, n in pair_keys:
        b = sides.get(("BEFORE", rnd, n))
        a = sides.get(("AFTER", rnd, n))
        if not b or not a:
            continue
        try:
            bd = float(b["diff_median_ns"])
            ad = float(a["diff_median_ns"])
            ratio = f"{ad / bd:.4f}" if bd != 0 else "n/a"
        except ValueError:
            ratio = "n/a"
        ratio_lines.append(
            f"| {rnd} | {n} | {b['diff_median_ns']} | {a['diff_median_ns']} | {ratio} |"
        )
    lines += ratio_lines

    arm_path = D / "results" / "launches-10660" / "summary-arms.tsv"
    if arm_path.exists():
        with arm_path.open(newline="") as fh:
            arms = list(csv.DictReader(fh, delimiter="\t"))
        lines += [
            "",
            "### Linalg ten-launch arms (job 10660)",
            "",
            "Ten separate process launches per arm, alternating BEFORE and AFTER. "
            "`diff` is `ours - bare` in ns, median over the 30 paired blocks in each launch; "
            "median and range over the 10 launches. All rows valid (A/A control within limit); "
            "SVD n=2 limit 200 ns, Cholesky n=2 limit 60 ns (REPORT for the launch arms).",
            "",
            "| row | arm | launches | ours median ns | ours range ns | bare median ns | bare range ns | diff median ns | diff range ns |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rec in arms:
            lines.append(
                f"| {rec['row']} | {rec['arm']} | {rec['n_launches']} | "
                f"{rec['ours_median_ns_median']} | [{rec['ours_median_ns_min']}, {rec['ours_median_ns_max']}] | "
                f"{rec['bare_median_ns_median']} | [{rec['bare_median_ns_min']}, {rec['bare_median_ns_max']}] | "
                f"{rec['diff_median_ns_median']} | [{rec['diff_median_ns_min']}, {rec['diff_median_ns_max']}] |"
            )

    (D / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

print(f"harvested {len(rows)} rows into {D / 'rows.tsv'}")
