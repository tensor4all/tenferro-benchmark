"""The sampled-einsum suites: what is recorded, what is only declared.

`benchmarks/cpu/sampled_einsum.yaml` and `benchmarks/gpu/sampled_einsum.yaml`
both declare rows that carry no number: the 1000-bitstring row and the
gather-free (v1) rows on the host, and every row on a device. Those gaps are the
point of the declaration, so they are also the part most likely to rot: the
schema could stop requiring a reason, a row could quietly become `recorded`
without a runner reaching it, or the GPU suite could start claiming a device
measurement that never happened. The checks below pin the three things that
would make such a claim false.
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import yaml  # noqa: E402

import validate_benchmark_suite as validator  # noqa: E402

CPU_SUITE = ROOT / "benchmarks" / "cpu" / "sampled_einsum.yaml"
GPU_SUITE = ROOT / "benchmarks" / "gpu" / "sampled_einsum.yaml"


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def recorded_at(suite: dict, threads: int) -> list[str]:
    """The rows `scripts/run_sampled_einsum.sh` collects at `threads`."""
    rows = []
    for problem in suite["problems"]:
        block = problem.get("sampled_einsum") or {}
        if block.get("status", "recorded") != "recorded":
            continue
        declared = block.get("threads")
        if declared and threads not in declared:
            continue
        rows.append(problem["id"])
    return rows


class SuiteValidationTest(unittest.TestCase):
    def test_both_suites_validate(self):
        for path in (CPU_SUITE, GPU_SUITE):
            self.assertTrue(validator.validate_suite(path), path.name)

    def test_declared_rows_carry_a_reason(self):
        for path in (CPU_SUITE, GPU_SUITE):
            suite = load(path)
            marker = "not recorded" if suite["suite_id"] == "cpu/sampled_einsum" else "not run on a device yet"
            for problem in suite["problems"]:
                block = problem.get("sampled_einsum") or {}
                if block.get("status") != "declared":
                    continue
                reason = block.get("not_run_reason")
                self.assertTrue(isinstance(reason, str) and reason.strip(), problem["id"])
                self.assertIn(marker, reason.lower(), problem["id"])

class CpuSuiteTest(unittest.TestCase):
    def setUp(self):
        self.suite = load(CPU_SUITE)

    def test_the_runner_collects_only_the_two_small_gather_rows(self):
        self.assertEqual(
            sorted(recorded_at(self.suite, 16)),
            ["n30m14_b100_c64", "n30m14_b10_c64"],
        )
        self.assertEqual(recorded_at(self.suite, 1), ["n30m14_b10_c64"])

    def test_the_recorded_rows_are_the_gathering_path(self):
        for problem in self.suite["problems"]:
            block = problem["sampled_einsum"]
            if block.get("status", "recorded") == "recorded":
                self.assertEqual(block.get("execution"), "gather", problem["id"])

    def test_the_1000_bitstring_row_is_declared_not_recorded(self):
        # tenferro-rs#2850: ~2.4 h per (warmup, run) at the v0 executor's rate.
        problem = {p["id"]: p for p in self.suite["problems"]}["n30m14_b1000_c64"]
        block = problem["sampled_einsum"]
        self.assertEqual(block["samples"], 1000)
        self.assertEqual(block["status"], "declared")
        self.assertIn("2850", block["not_run_reason"])

    def test_both_paths_exist_at_both_bitstring_counts(self):
        pairs = {
            (p["sampled_einsum"]["samples"], p["sampled_einsum"]["execution"])
            for p in self.suite["problems"]
        }
        for samples in (100, 1000):
            for execution in ("gather", "gather_free"):
                self.assertIn((samples, execution), pairs)

    def test_every_row_states_the_circuit_and_the_step_geometry(self):
        # The path is fixed, so 223 steps at every bitstring count; the pair-step
        # count and the dominant step are what the plan builds at that count, and
        # both were read from `--plan-only` rather than guessed: 11 pair steps at
        # 10 bitstrings, 6 from 100 up, and the same dense step 123 dominating by
        # multiply-adds (its cost does not depend on the sample axis).
        pair_steps = {10: 11, 100: 6, 1000: 6}
        dominant = {"step": 123, "kind": "dense", "out_elements": 1073741824, "flops": 137438953472.0}
        for problem in self.suite["problems"]:
            block = problem["sampled_einsum"]
            self.assertEqual(block["circuit"], {"qubits": 30, "cycles": 14}, problem["id"])
            geometry = block["geometry"]
            self.assertEqual(geometry["steps"], 223, problem["id"])
            self.assertEqual(geometry["pair_steps"], pair_steps[block["samples"]], problem["id"])
            self.assertEqual(geometry["dominant"], dominant, problem["id"])

    def test_the_geometry_matches_the_plan_the_binary_prepares(self):
        # `benchmark_cpu_sampled_einsum --plan-only` is the only way a declared
        # geometry can be checked without spending the execution; the recorded
        # rows repeat the same three numbers in their JSON.
        binary = ROOT / "target" / "release" / "benchmark_cpu_sampled_einsum"
        if not binary.exists():
            self.skipTest("build benchmark_cpu_sampled_einsum to check the declared geometry")
        fixture = "data/instances/sampled_einsum/n30m14"
        for problem in self.suite["problems"]:
            block = problem["sampled_einsum"]
            params = json.dumps(
                {
                    "fixture": fixture,
                    "bitstrings": block["samples"],
                    "dtype": block["storage_dtype"],
                    "execution": "gather",
                    "qubits": 30,
                    "cycles": 14,
                    "threads": 1,
                }
            )
            out = subprocess.run(
                [str(binary), "--case", problem["id"], "--threads", "1", "--plan-only", "--params", params],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            report = json.loads(out)
            geometry = block["geometry"]
            self.assertEqual(report["steps"], geometry["steps"], problem["id"])
            self.assertEqual(report["pair_steps"], geometry["pair_steps"], problem["id"])
            self.assertEqual(report["dominant_step"]["step"], geometry["dominant"]["step"], problem["id"])
            self.assertEqual(report["dominant_step"]["out_elements"], geometry["dominant"]["out_elements"], problem["id"])
            self.assertEqual(report["dominant_step"]["flops"], geometry["dominant"]["flops"], problem["id"])


class GpuSuiteTest(unittest.TestCase):
    def setUp(self):
        self.suite = load(GPU_SUITE)

    def test_no_row_has_run_on_a_device_yet(self):
        self.assertTrue(self.suite["problems"])
        for problem in self.suite["problems"]:
            block = problem["sampled_einsum"]
            self.assertEqual(block["status"], "declared", problem["id"])
            self.assertIn("not run on a device yet", block["not_run_reason"].lower(), problem["id"])

    def test_the_runner_would_collect_nothing(self):
        self.assertEqual(recorded_at(self.suite, 1), [])

    def test_the_suite_measures_only_and_says_why(self):
        verify = self.suite["defaults"]["verify"]
        self.assertEqual(verify["mode"], "measure_only")
        self.assertTrue(verify["reason"].strip())

    def test_the_declaration_covers_the_same_axes_as_the_host_suite(self):
        pairs = {
            (p["sampled_einsum"]["samples"], p["sampled_einsum"]["execution"])
            for p in self.suite["problems"]
        }
        for samples in (100, 1000):
            for execution in ("gather", "gather_free"):
                self.assertIn((samples, execution), pairs)

    def test_every_row_declares_a_working_set_above_the_family_floor(self):
        import regime_policy

        floor = regime_policy.FAMILY_FLOORS["sampled_einsum"]
        for problem in self.suite["problems"]:
            self.assertGreaterEqual(problem["size_elements"], floor.elements, problem["id"])


class FormatterTest(unittest.TestCase):
    def test_the_formatter_renders_a_recorded_row(self):
        import format_sampled_einsum_results as formatter

        row = {
            "case_id": "n30m14_b10_c64",
            "threads": 16,
            "bitstrings": 10,
            "execution": "gather",
            "qubits": 30,
            "cycles": 14,
            "steps": 223,
            "pair_steps": 6,
            "dominant_step": {
                "step": 172,
                "kind": "pairs",
                "rows_left": 4,
                "rows_right": 4,
                "rows": 16,
                "out_elements": 1073741824,
                "flops": 137438953472.0,
            },
            "median_seconds": 40.0,
            "peak_gib_planned": 16.0,
            "executed_peak_gib": 16.0,
            "peak_rss_gib": 16.5,
            "fidelity": 0.9999999996,
        }
        self.assertEqual(formatter.circuit_label(row), "30q × 14c")
        self.assertEqual(formatter.peak_label(row), "16.00 / 16.00")
        step = formatter.step_label(row)
        self.assertIn("223 (6 pair)", step)
        self.assertIn("#172", step)
        self.assertIn("1.07G out", step)
        json.dumps(row)  # the row is what the runner writes


if __name__ == "__main__":
    unittest.main()
