#!/usr/bin/env python3
"""Harvest the p403.3 evo2 cpu_overhead_gate rows from results/*/rows.tsv.

Pins:
  BEFORE = pr_base  852e153543f4d67661506349fbd751490773650c
  AFTER  = pr_head  437bf9445ff8e20e4b43e5472e6d149142c85a69

Suite sources:
  fft    crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs
         both pins, sha256 a041dc30ead97b079a30eeddd02f15d7e67f9aaae7203caeaa2dccb5b1232813
  linalg crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs
         absent at BEFORE, AFTER sha256 0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2

The side is taken from revision_role in each result directory's meta.txt
(pr_base -> BEFORE, pr_head -> AFTER).  Rehearsal records have no meta.txt,
so the role is inferred from the 40-hex revision in rows.tsv.

Writes rows.tsv, rows.csv, table.md in the campaign folder (or argv[1]) and
prints the pins, per-suite tables and the FFT ratio = after/before on diff ns.
"""
import csv
import pathlib
import sys

D = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent)

ROLES = {
    "pr_base": ("BEFORE", "852e153543f4d67661506349fbd751490773650c"),
    "pr_head": ("AFTER", "437bf9445ff8e20e4b43e5472e6d149142c85a69"),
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
     {"BEFORE": "absent",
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
    f"BEFORE (pr_base): {ROLES['pr_base'][1]}",
    f"AFTER  (pr_head): {ROLES['pr_head'][1]}",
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

    (D / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

print(f"harvested {len(rows)} rows into {D / 'rows.tsv'}")
