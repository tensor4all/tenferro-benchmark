#!/usr/bin/env python3
"""Format cpu/sampled_einsum JSON rows as Markdown.

Usage:
    python scripts/format_sampled_einsum_results.py \\
        data/results/<target_profile>/cpu/sampled_einsum/<timestamp>/sampled_einsum_<case>_t<N>_<ts>.json ... \\
        [--run-metadata .../run.yaml] [--output result/<profile>/cpu/sampled_einsum.md]

Each input is one JSON object from src/bin/benchmark_cpu_sampled_einsum.rs. A
case is one sampled einsum over the n30m14 export at a given bitstring count and
executor path; the page reports seconds, seconds per sample, the plan's planned
and executed peak live temporaries, the process high-water RSS, the step
geometry and the amplitude fidelity.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from collect_cpu_info import collect_cpu_info, markdown as cpu_info_markdown  # noqa: E402


def load(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        row = json.load(fh)
    required = (
        "case_id",
        "threads",
        "bitstrings",
        "median_seconds",
        "peak_gib_planned",
        "fidelity",
    )
    missing = [key for key in required if key not in row]
    if missing:
        raise SystemExit(f"{path}: missing {missing!r}")
    return row


def circuit_label(row: dict[str, Any]) -> str:
    qubits, cycles = row.get("qubits"), row.get("cycles")
    if isinstance(qubits, int) and isinstance(cycles, int):
        return f"{qubits}q × {cycles}c"
    return "-"


def step_label(row: dict[str, Any]) -> str:
    steps = row.get("steps")
    pair_steps = row.get("pair_steps")
    if not isinstance(steps, int):
        return "-"
    text = f"{steps}" if not isinstance(pair_steps, int) else f"{steps} ({pair_steps} pair)"
    dominant = row.get("dominant_step") or {}
    if isinstance(dominant, dict) and "step" in dominant:
        parts = [f"#{dominant['step']}", str(dominant.get("kind", "?"))]
        out = dominant.get("out_elements")
        if isinstance(out, int):
            parts.append(f"{out / 1e9:.2f}G out")
        flops = dominant.get("flops")
        if isinstance(flops, (int, float)):
            parts.append(f"{flops:.2e} madds")
        rows = dominant.get("rows")
        if isinstance(rows, int):
            parts.append(f"rows {rows}")
        chunks = dominant.get("chunks")
        if isinstance(chunks, int):
            parts.append(f"{chunks} chunks")
        text += "; " + " ".join(parts)
    return text


def gather_label(row: dict[str, Any]) -> str:
    """The gather counters: rows gathered, then how many chunks they came in.

    `gathered_rows == 0` is the criterion that a `gather_free` (v1) row really
    ran v1: it is zero when nothing was gathered, and v0 gathers on this
    workload. Both counters are emitted by `execute_with_stats()`.
    """
    gathered = row.get("gathered_rows")
    chunks = row.get("chunks")
    if not isinstance(gathered, int):
        return "-"
    text = f"{gathered:,}"
    if isinstance(chunks, int):
        text += f" / {chunks}"
    return text


def peak_label(row: dict[str, Any]) -> str:
    planned = row.get("peak_gib_planned")
    executed = row.get("executed_peak_gib")
    if not isinstance(planned, (int, float)):
        return "-"
    text = f"{planned:.2f}"
    if isinstance(executed, (int, float)):
        text += f" / {executed:.2f}"
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--run-metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [load(path) for path in args.inputs]
    rows.sort(key=lambda row: (row["threads"], row["bitstrings"]))

    lines = [
        "# CPU Sampled Einsum (n30m14)",
        "",
        "- Suite: `cpu/sampled_einsum`",
    ]
    if args.run_metadata is not None:
        run = json.loads(json.dumps({}))  # placeholder for symmetry
        try:
            import yaml

            run = yaml.safe_load(args.run_metadata.read_text()) or {}
        except Exception:  # noqa: BLE001 - metadata is advisory
            run = {}
        timestamp = run.get("timestamp")
        if timestamp:
            lines.append(f"- Collected at: `{timestamp}`")
        commit = (run.get("tenferro_rs") or {}).get("commit")
        if commit:
            lines.append(f"- tenferro-rs: `{commit}`")
    lines.append("")
    lines.append(cpu_info_markdown(collect_cpu_info()).rstrip())
    lines.append("")

    lines.append(
        "The workload is the 30-qubit, 14-cycle Sycamore circuit exported by "
        "`Fanerst/sampled-einsum` (`data/n30m14`), evaluated as one sampled "
        "einsum: `Y[s] = T[sigma_s]` without forming `T`. The fixture is the "
        "exporter's own export, vendored with its SHA-256 in "
        "`data/instances/sampled_einsum/n30m14/`. The plan is prepared outside "
        "the clock and `SampledEinsumPlan::execute` is timed; amplitudes are "
        "checked against the export's dense reference."
    )
    lines.append("")
    lines.append(
        "| threads | case | path | circuit | bitstrings | steps | seconds | s/sample | planned/executed peak (GiB) | gathered rows / chunks | RSS (GiB) | fidelity |"
    )
    lines.append("|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        rss = row.get("peak_rss_gib")
        rss_text = f"{rss:.2f}" if isinstance(rss, (int, float)) else "-"
        lines.append(
            f"| {row['threads']} | `{row['case_id']}` | "
            f"{row.get('execution', 'gather')} | {circuit_label(row)} | "
            f"{row['bitstrings']} | {step_label(row)} | "
            f"{row['median_seconds']:.2f} | "
            f"{row['median_seconds'] / row['bitstrings']:.3f} | "
            f"{peak_label(row)} | {gather_label(row)} | {rss_text} | "
            f"{row['fidelity']:.10f} |"
        )
    lines.append("")
    lines.append(
        "`planned/executed peak` is the plan's live-temporary high-water mark "
        "(`report().peak_elements`) next to what the executor actually held "
        "(`execute_with_stats().peak_elements`); `RSS` is the process high-water "
        "mark (Linux `VmHWM`). `steps` is the planned step count with its pair "
        "steps, then the dominant step (the most multiply-adds): its index, kind, "
        "output elements, multiply-adds and row count, and its chunk count when "
        "it is a `pairs` step. `gathered rows / chunks` is "
        "`execute_with_stats().gathered_rows` next to `execute_with_stats().chunks`: "
        "the gathered-rows counter is what tells a `gather_free` (v1) row from a "
        "`gather` one — a v1 row is only v1 when it reports zero gathered rows on "
        "a workload v0 gathers. The 1000-bitstring rows "
        "and the `gather_free` (v1) rows are declared in "
        "`benchmarks/cpu/sampled_einsum.yaml` with a reason and are "
        "not collected: 1000 bitstrings is hours per run at the ported v0 "
        "executor's rate (tenferro-rs#2850), and the gather-free path has no "
        "public selector at the tenferro-rs pin."
    )
    lines.append("")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines).rstrip() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
