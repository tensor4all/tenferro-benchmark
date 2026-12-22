#!/usr/bin/env python3
"""Generate the cpu/latency fixed case definitions (tenferro-benchmark#614).

The case is the f32 ``[2,2]`` ``exp`` eager per-op overhead measurement of
tenferro-rs #2775 / #3082: a chain of N forward ``exp`` calls (N = 10 and 100)
with backward for tracked inputs and a separate backward-only diagnostic.
Per-op time is the slope between N = 10 and N = 100, for three arms at threads 1 and 8, against the LibTorch C++ CPU reference
arm introduced in tenferro-benchmark #548.

Run ``python3 scripts/generate_cpu_latency_cases.py`` after editing either the
table below or the suite text; ``--check`` fails when the checked-in files are
stale.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = ROOT / "data/instances/cpu_latency.json"
SUITE = ROOT / "benchmarks/cpu/latency.yaml"
SUITE_ID = "cpu/latency"
THREADS = (1, 8)
N_VALUES = (10, 100)
INPUT = [0.1, 0.2, 0.3, 0.4]
REFS = ["tenferro-rs#2775", "tenferro-rs#2874", "tenferro-rs#3082", "tenferro-benchmark#614"]

# (arm id, human label, tenferro side, LibTorch side, note)
ARMS = (
    (
        "forward_direct_vs_inference",
        "forward, direct vs inference",
        "concrete TensorAnalytic::exp_read",
        "at::exp under c10::InferenceMode",
        "Allocating exp chain; distinct API paths, not compute-only parity",
    ),
    (
        "forward_eager_untracked",
        "forward, eager untracked",
        "EagerSession::exp on a constant_from leaf",
        "at::exp on a plain requires_grad=false tensor",
        "N chained exp on f32 [2,2]; inputs do not track a derivative",
    ),
    (
        "forward_eager_tracked",
        "forward, eager tracked",
        "EagerSession::exp on a variable_from leaf",
        "at::exp on a requires_grad=true tensor",
        "N chained exp on f32 [2,2]; tracked forward only, without backward",
    ),
    (
        "forward_backward_eager_tracked",
        "forward + backward, eager tracked",
        "EagerSession::exp on a variable_from leaf followed by reduce_sum and backward",
        "at::exp on a requires_grad=true tensor followed by sum and backward",
        "One interval covers forward, scalar loss and backward on a fresh tracked leaf",
    ),
    (
        "backward",
        "backward",
        "EagerSession::backward after the N-exp forward graph",
        "Tensor::backward after the N-exp forward graph",
        "untimed N-exp graph plus scalar loss, one timed backward",
    ),
)

DESCRIPTION = (
    "Fixed eager per-op overhead case from tenferro-rs #2775/#2874/#3082: f32 [2,2] "
    "exp applied N times (N = 10 and 100), covering direct/inference, eager untracked, "
    "tracked forward-only, combined tracked forward+backward, and a separate backward-only "
    "diagnostic (10 ratio rows across threads 1 and 8; direct and untracked are forward-only) "
    "against the LibTorch C++ CPU reference arm of #548. Per-op microseconds are the slope "
    "across N = 10 -> 100, never one N. Inputs, engines, thread pools, eager runtimes and "
    "(for backward) the forward graph are outside the timer. The ratio tenferro/libtorch is "
    "report-only: every arm x thread row names the #2775 goal of <= 1.0 and never fails the "
    "run. The first recording is a separate records PR on evo2."
)


def generate_instances():
    rows = []
    for arm, label, tenferro_side, torch_side, note in ARMS:
        for threads in THREADS:
            rows.append(
                {
                    "id": f"{arm}_t{threads}",
                    "refs": list(REFS),
                    "arm": arm,
                    "label": label,
                    "backend": "tenferro-rs",
                    "op": "exp_chain",
                    "libtorch_op": "exp_chain",
                    "dtype": "f32",
                    "shape": [2, 2],
                    "n_values": list(N_VALUES),
                    "threads": threads,
                    "backend_thread_budget": threads,
                    "at_set_num_threads": threads,
                    "input": list(INPUT),
                    "tenferro_side": tenferro_side,
                    "libtorch_side": torch_side,
                    "intent": (
                        f"tenferro-rs #2775/#3082 fixed case: {label}, f32 [2,2] "
                        f"exp chain N=10/100, threads={threads}, slope per op."
                    ),
                    "note": note,
                    "params": {
                        "kind": "cpu_latency_exp_chain",
                        "arm": arm,
                        "dtype": "f32",
                        "shape": [2, 2],
                        "input": list(INPUT),
                    },
                }
            )
    return rows


def generate_suite(instances):
    return {
        "schema_version": 1,
        "suite_id": SUITE_ID,
        "title": "CPU latency: eager per-op overhead on f32 [2,2] exp vs LibTorch C++",
        "description": DESCRIPTION,
        "defaults": {
            "device": {"kind": "cpu", "ordinal": 0},
            "regime": "latency",
            "measure": "per_call",
            "run": {
                "warmups": 5,
                "runs": 9,
                "min_runtime_ms": 10,
                "timing_scope": "steady_state_host_api",
            },
            "verify": {
                "reference": (
                    "independent f64 single-step exp check; N-exp values are allowed "
                    "to overflow f32 because exp^N leaves [0,1]"
                ),
                "rtol": 1.0e-6,
                "atol": 0,
            },
        },
        "backends": ["tenferro-rs", "libtorch-cpp"],
        "problems": {
            "source": "data/instances/cpu_latency.json",
            "include": [row["id"] for row in instances],
        },
    }


def rendered():
    instances = generate_instances()
    suite = generate_suite(instances)
    instance_text = json.dumps(instances, indent=1) + "\n"
    suite_text = (
        "# Generated by scripts/generate_cpu_latency_cases.py; do not edit.\n"
        + yaml.safe_dump(suite, sort_keys=False, width=100)
    )
    return {INSTANCES: instance_text, SUITE: suite_text}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if files are stale")
    args = parser.parse_args(argv)
    expected = rendered()
    stale = []
    for path, text in expected.items():
        current = path.read_text(encoding="utf-8") if path.is_file() else None
        if args.check:
            if current != text:
                stale.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    if stale:
        for path in stale:
            print(f"{path}: stale; run scripts/generate_cpu_latency_cases.py", file=sys.stderr)
        return 1
    if not args.check:
        for path in expected:
            print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
