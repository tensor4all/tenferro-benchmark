#!/usr/bin/env python3
"""Format CPU FFT benchmark CSV rows as a backend comparison table."""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

NOT_COMPARABLE_STATUS = "not comparable"
_OPS_PER_SAMPLE_RE = re.compile(r"\boperations_per_sample=(\d+)\b")


BACKEND_ORDER = [
    "tenferro-fft-immediate",
    "tenferro-fft-read",
    "tenferro-fft-executor-cached",
    "tenferro-fft-eager",
    "tenferro-fft-trace",
    "pytorch-cpu",
]

BACKEND_LABELS = {
    "tenferro-fft-immediate": "tenferro-rs one-shot diagnostic (ms)",
    "tenferro-fft-read": "tenferro-rs TensorRead API (ms)",
    "tenferro-fft-executor-cached": "tenferro-rs cached primary (ms)",
    "tenferro-fft-eager": "tenferro-rs eager mode (ms)",
    "tenferro-fft-trace": "tenferro-rs trace mode (ms)",
    "pytorch-cpu": "PyTorch torch.fft (ms)",
}


def row_value(row: dict[str, str], name: str) -> str:
    return row.get(name, "").strip()


def extract_operations_per_sample(notes: str) -> int | None:
    """Return the recorded ``operations_per_sample`` integer from CSV notes, if any."""
    if not notes:
        return None
    match = _OPS_PER_SAMPLE_RE.search(notes)
    if not match:
        return None
    value = int(match.group(1))
    return value if value >= 1 else None


def row_key_id(key: tuple[str, str, str, str, str]) -> str:
    """Stable string key for a ``(suite, benchmark, dtype, threads, shape)`` row."""
    return "|".join(key)


def unequal_calls_per_sample_rows(
    paths: list[Path],
    setup_inclusive_backends: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Detect rows whose measured arms recorded different ``operations_per_sample`` (#628).

    Rows whose arms cannot be equalized are marked ``"not comparable"`` in
    ``run.yaml`` and left out of charted ratios rather than fabricating a
    per-call number.
    """
    excluded = setup_inclusive_backends or {}
    ops_by_key: dict[tuple[str, str, str, str, str], dict[str, int]] = defaultdict(dict)
    for path in paths:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                backend = row_value(row, "backend")
                if not backend or backend in excluded:
                    continue
                if row_value(row, "status") != "ok":
                    continue
                ops = extract_operations_per_sample(row_value(row, "notes"))
                if ops is None:
                    continue
                key = (
                    row_value(row, "suite"),
                    row_value(row, "benchmark"),
                    row_value(row, "dtype"),
                    row_value(row, "threads"),
                    row_value(row, "shape"),
                )
                ops_by_key[key][backend] = ops

    not_comparable: dict[str, dict[str, Any]] = {}
    for key, counts in sorted(ops_by_key.items()):
        if len(set(counts.values())) > 1:
            detail = ", ".join(f"{backend}={count}" for backend, count in sorted(counts.items()))
            not_comparable[row_key_id(key)] = {
                "status": NOT_COMPARABLE_STATUS,
                "reason": f"unequal calls-per-sample across arms ({detail}); excluded from charts (tenferro-benchmark#628)",
                "operations_per_sample": dict(sorted(counts.items())),
            }
    return not_comparable


def format_value(row: dict[str, str]) -> str:
    median_ms = row_value(row, "median_ms")
    iqr_ms = row_value(row, "iqr_ms")
    if not median_ms:
        status = row_value(row, "status") or "-"
        return status if status != "ok" else "-"
    if iqr_ms:
        return f"{float(median_ms):.3f} ± {float(iqr_ms):.3f}"
    return f"{float(median_ms):.3f}"


def format_table(
    paths: list[Path],
    setup_inclusive_backends: dict[str, str] | None = None,
    not_comparable_rows: dict[str, Any] | None = None,
) -> str:
    setup_inclusive_backends = setup_inclusive_backends or {}
    detected_not_comparable = unequal_calls_per_sample_rows(paths, setup_inclusive_backends)
    merged_not_comparable: dict[str, dict[str, Any]] = dict(detected_not_comparable)
    for row_id, spec in (not_comparable_rows or {}).items():
        if isinstance(spec, dict):
            merged_not_comparable[str(row_id)] = dict(spec)
        else:
            merged_not_comparable[str(row_id)] = {
                "status": NOT_COMPARABLE_STATUS,
                "reason": str(spec),
            }
    backends = [backend for backend in BACKEND_ORDER if backend not in setup_inclusive_backends]
    by_key: dict[tuple[str, str, str, str, str], dict[str, str]] = defaultdict(dict)
    notes: set[str] = set()
    for path in paths:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                backend = row_value(row, "backend")
                if backend in setup_inclusive_backends:
                    continue
                key = (
                    row_value(row, "suite"),
                    row_value(row, "benchmark"),
                    row_value(row, "dtype"),
                    row_value(row, "threads"),
                    row_value(row, "shape"),
                )
                if backend:
                    by_key[key][backend] = format_value(row)
                note = row_value(row, "notes")
                if note:
                    notes.add(f"{backend}: {note}")

    lines = [
        "## CPU FFT Benchmark Items",
        "",
        "Median ± IQR (ms). Missing backends are shown as `-`.",
        "",
    ]
    if setup_inclusive_backends:
        lines.extend([
            "### Timing audit",
            "",
            "The raw CSV files retain these setup-inclusive measurements as noncompliant diagnostics.",
            "",
            *(f"- `{backend}`. {reason}" for backend, reason in sorted(setup_inclusive_backends.items())),
            "",
        ])
    else:
        lines.extend([
            'Timing audit: PyTorch 2.12 CPU torch.fft creates and commits a DFTI descriptor per call even after warmup ([upstream source](https://github.com/pytorch/pytorch/blob/7661cd9c6b841b62b7f411aa52ec51f05457263b/aten/src/ATen/native/mkl/SpectralOps.cpp#L490)). Its rows include setup and are noncompliant as operation-only performance evidence; warmed execution does not remove that setup. Input tensors are untimed and allocation-returning calls retain output allocation. Traced calls also include internal session work. No historical timing values have been edited.',
            "",
        ])
    if merged_not_comparable:
        lines.extend([
            "### Comparability",
            "",
            "The following rows could not be equalized across arms (marked `not comparable` in `run.yaml`) and are excluded from charted ratios; no per-call number is fabricated.",
            "",
            *(
                f"- `{row_id}`: {spec.get('reason') or NOT_COMPARABLE_STATUS}"
                for row_id, spec in sorted(merged_not_comparable.items())
            ),
            "",
        ])
    table_header = [
        "| suite | benchmark | dtype | threads | shape | "
        + " | ".join(BACKEND_LABELS[b] for b in backends)
        + " |",
        "|---|---|---:|---:|---|"
        + "|".join("---:" for _ in backends)
        + "|",
    ]
    current_suite = None
    for key in sorted(by_key):
        if key[0] != current_suite:
            current_suite = key[0]
            title = "Explicit setup diagnostics" if current_suite == "cpu/fft_setup" else "Operation execution"
            lines.extend([f"### {title}", "", *table_header])
        suite, benchmark, dtype, threads, shape = key
        values = by_key[key]
        is_nc = row_key_id(key) in merged_not_comparable
        shape_cell = f"`{shape}` ({NOT_COMPARABLE_STATUS})" if is_nc else f"`{shape}`"
        lines.append(
            "| "
            + " | ".join(
                [
                    suite,
                    f"`{benchmark}`",
                    dtype,
                    threads,
                    shape_cell,
                    *(values.get(backend, "-") for backend in backends),
                ]
            )
            + " |"
        )

    if notes:
        lines.extend(["", "Notes:", ""])
        for note in sorted(notes):
            lines.append(f"- {note}")

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <cpu-fft.csv>...", file=sys.stderr)
        sys.exit(1)
    sys.stdout.write(format_table([Path(value) for value in sys.argv[1:]]))


if __name__ == "__main__":
    main()
