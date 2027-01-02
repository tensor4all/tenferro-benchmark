#!/usr/bin/env python3
"""Harvest T14 gate SUMMARY rows and per-launch meta into Markdown tables.

Reads results/<suite>.log and results/meta/<suite>.meta.txt, writes a Markdown
table file (--table) and optionally updates the table sections of an existing
README (--readme). Every table gets a header line naming the env arm (plain /
six-vars-1) and the job's CPUs (cpus-per-task, nproc, Cpus_allowed_list).
"""
import argparse
import pathlib
import re

SUITES = ["fft", "ops", "linalg", "contraction"]
LEFT_OUT = ["structural", "indexing", "reduce", "softmax", "norm"]
META_FIELDS = [
    "env_arm",
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "slurm_job_id", "slurm_job_name", "slurm_cpus_per_task",
    "slurm_job_cpus_per_node", "nproc", "nproc_all", "cpus_allowed_list", "pin",
    "launches",
]


def read_meta(path):
    meta = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                meta[key.strip()] = value.strip()
    return meta


def meta_line(results, suite):
    meta = read_meta(results / "meta" / f"{suite}.meta.txt")
    if not meta:
        return f"Run env: meta not recorded for {suite} (no results/meta/{suite}.meta.txt)."
    parts = [f"{key}={meta.get(key, 'UNSET')}" for key in META_FIELDS]
    return "Run env: " + "; ".join(parts) + "."


def fields_of(rest):
    return dict(re.findall(r"(\w+)=([^\s]+)", rest))


def table_for(suite, lines):
    rows = []
    if suite == "fft":
        header = ["length", "launches", "ours_ns", "bare_ns", "diff_ns", "constant_ns",
                  "constant_diff_ns", "mhz_median", "mhz_min", "gate"]
        for line in lines:
            if not line.startswith("SUMMARY "):
                continue
            f = fields_of(line[len("SUMMARY "):])
            rows.append([f.get("length", ""), f.get("launches", ""),
                         f.get("ours_median_ns", ""),
                         f.get("bare_median_ns", ""), f.get("diff_median_ns", ""),
                         f.get("constant_median_ns", ""),
                         f.get("constant_diff_median_ns", ""),
                         f.get("mhz_median", ""), f.get("mhz_min", ""),
                         f.get("gate", "")])
    elif suite == "ops":
        header = ["case", "length", "launches", "ours_ns", "bare_ns", "diff_ns",
                  "mhz_median", "mhz_min", "gate"]
        for line in lines:
            if not line.startswith("SUMMARY "):
                continue
            f = fields_of(line[len("SUMMARY "):])
            rows.append([f.get("case", ""), f.get("length", ""),
                         f.get("launches", ""),
                         f.get("ours_median_ns", ""), f.get("bare_median_ns", ""),
                         f.get("diff_median_ns", ""), f.get("mhz_median", ""),
                         f.get("mhz_min", ""), f.get("gate", "")])
    elif suite in ("structural", "indexing", "reduce", "softmax", "norm"):
        header = ["length", "ours_ns", "bare_ns", "diff_ns", "ours_alloc",
                  "bare_alloc", "gate"]
        for line in lines:
            if not line.startswith("SUMMARY "):
                continue
            f = fields_of(line[len("SUMMARY "):])
            rows.append([f.get("length", ""), f.get("ours_median_ns", ""),
                         f.get("bare_median_ns", ""), f.get("diff_median_ns", ""),
                         f.get("ours_alloc_per_call", ""),
                         f.get("bare_alloc_per_call", ""), f.get("gate", "")])
    elif suite == "linalg":
        header = ["op", "n", "dtype", "threads", "baseline", "calls", "launches",
                  "ours", "bare", "difference", "control", "mhz_median", "mhz_min",
                  "verdict"]
        for line in lines:
            if not line.startswith("SUMMARY "):
                continue
            rest = line[len("SUMMARY "):]
            m = re.match(r"^(\S+) n=(\d+)\s+(.*)$", rest)
            if not m:
                continue
            op, n, tail = m.group(1), m.group(2), m.group(3)
            f = fields_of(tail)
            tokens = tail.split()
            dtype = tokens[0] if len(tokens) > 1 and tokens[0] in ("f64", "c64") else "-"
            rows.append([op, n, dtype, f.get("threads", "-"), f.get("baseline", "-"),
                         f.get("calls", ""), f.get("launches", ""),
                         f.get("ours", ""), f.get("bare", ""),
                         f.get("difference", ""), f.get("control", ""),
                         f.get("mhz_median", ""), f.get("mhz_min", ""),
                         f.get("verdict", "")])
    elif suite == "contraction":
        header = ["shape/case", "dtype/bare", "threads", "baseline", "reps",
                  "launches", "ours_ns", "bare_ns", "diff_ns", "mhz_median",
                  "mhz_min", "gate"]
        for line in lines:
            if not line.startswith("SUMMARY "):
                continue
            rest = line[len("SUMMARY "):]
            f = fields_of(rest)
            if rest.startswith("shape="):
                rows.append([f.get("shape", ""), f.get("bare", ""), "-", "-",
                             f.get("reps", ""), f.get("launches", ""),
                             f.get("ours_median_ns", ""),
                             f.get("bare_median_ns", ""), f.get("diff_median_ns", ""),
                             f.get("mhz_median", ""), f.get("mhz_min", ""),
                             f.get("gate", "")])
            else:
                ident = re.sub(r"\s+(?:dtype|threads|baseline)=\S+", "",
                               rest.split(" reps=")[0])
                rows.append([ident, f.get("dtype", ""), f.get("threads", "-"),
                             f.get("baseline", "-"), f.get("reps", ""),
                             f.get("launches", ""),
                             f.get("ours_median_ns", ""), f.get("bare_median_ns", ""),
                             f.get("diff_median_ns", ""), f.get("mhz_median", ""),
                             f.get("mhz_min", ""), f.get("gate", "")])
    else:
        return [], []
    return header, rows


def render_section(suite, header, rows, results):
    rows = sorted(rows, key=lambda r: 0 if r[-1] not in ("REPORT", "") else 1)
    lines = [f"## {suite} ({len(rows)} rows)", "", meta_line(results, suite), ""]
    if not rows:
        return lines
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return lines


def replace_sections(text, sections):
    lines = text.splitlines()
    for suite, section in sections.items():
        start = None
        for i, line in enumerate(lines):
            if re.match(rf"^## {re.escape(suite)}\b", line):
                start = i
                break
        if start is None:
            if lines and lines[-1] != "":
                lines.append("")
            lines.extend(section)
            continue
        end = len(lines)
        for j in range(start + 1, len(lines)):
            if lines[j].startswith("## "):
                end = j
                break
        lines[start:end] = section
    return "\n".join(lines).rstrip("\n") + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--table", default="table.md")
    ap.add_argument("--readme", default=None)
    a = ap.parse_args()
    results = pathlib.Path(a.results)
    sections = {}
    all_lines = ["# p442.3 — T14 gate harness tables", "",
                 "Suites left out (five repaired ops, p1083.60): "
                 + ", ".join(LEFT_OUT) + ".", ""]
    for suite in SUITES:
        log = results / f"{suite}.log"
        lines = log.read_text().splitlines() if log.exists() else []
        header, rows = table_for(suite, lines)
        section = render_section(suite, header, rows, results)
        sections[suite] = section
        all_lines.extend(section)
    pathlib.Path(a.table).write_text("\n".join(all_lines).rstrip("\n") + "\n")
    if a.readme:
        readme = pathlib.Path(a.readme)
        if readme.exists():
            readme.write_text(replace_sections(readme.read_text(), sections))


if __name__ == "__main__":
    main()
