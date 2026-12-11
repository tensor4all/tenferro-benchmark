"""The LibTorch reference plan and its ratio orientation stay consistent."""

import importlib.util
import os
from pathlib import Path
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/benchmark_libtorch_reference.py"


def load_script():
    spec = importlib.util.spec_from_file_location("benchmark_libtorch_reference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LibTorchReferencePlanTest(unittest.TestCase):
    def setUp(self):
        self.module = load_script()

    def test_every_included_case_names_its_arms(self):
        suite, cases = self.module.load_plan()
        self.assertEqual(suite["suite_id"], "cpu/libtorch_reference")
        self.assertEqual(len(cases), 40)
        self.assertEqual(
            {(case["op"], case["n"]) for case in cases},
            {
                (op, n)
                for op in (
                    "dot_general_into",
                    "add",
                    "owned_add_into",
                    "scale_real",
                    "exp",
                    "reduce_sum_all",
                    "reduce_sum_axis",
                    "matmul_alloc",
                    "transpose_contiguous",
                    "empty_alloc",
                )
                for n in (2, 4, 8, 16)
            },
        )
        for case in cases:
            arms = self.module.arms_for(case)
            self.assertIn("libtorch-cpp", arms, case["id"])
            if case["op"] == "empty_alloc":
                # The allocation floor is LibTorch-only: no tenferro params, no ratio.
                self.assertEqual(arms, ("libtorch-cpp",), case["id"])
                self.assertIsNone(case["params"], case["id"])
                continue
            self.assertEqual(arms, ("tenferro-rs", "libtorch-cpp"), case["id"])
            self.assertEqual(case["params"]["fixture"], case["fixture"], case["id"])
            self.assertIn(
                case["at_op"],
                {
                    "mm_out",
                    "mm",
                    "add",
                    "add_out",
                    "mul",
                    "exp",
                    "sum",
                    "sum(a, 1)",
                    "t().contiguous()",
                },
                case["id"],
            )

    def test_the_two_2769_rows_are_report_only_gates(self):
        gates = self.module.gate_rows([])
        self.assertEqual(
            [(gate["case_id"], gate["max_ratio"]) for gate in gates],
            [("dot_general_into_f64_n4", 1.5), ("add_f64_n4", 1.5)],
        )
        for gate in gates:
            self.assertFalse(gate["blocking"])
            self.assertEqual(gate["status"], "not_measured")
            self.assertIsNone(gate["measured_ratio"])

    def test_gate_reports_distance_without_blocking(self):
        rows = [
            {
                "case_id": case_id,
                "op": op,
                "libtorch_op": op,
                "at_op": op,
                "n": 4,
                "samples": 18,
                "tenferro_ns": tenferro,
                "libtorch_ns": 1000.0,
                "ratio": tenferro / 1000.0,
            }
            for case_id, op, tenferro in (
                ("dot_general_into_f64_n4", "dot_general_into", 2000.0),
                ("add_f64_n4", "add", 500.0),
            )
        ]
        gates = {gate["case_id"]: gate for gate in self.module.gate_rows(rows)}
        self.assertEqual(gates["dot_general_into_f64_n4"]["status"], "above_target")
        self.assertAlmostEqual(gates["dot_general_into_f64_n4"]["measured_ratio"], 2.0)
        self.assertEqual(gates["add_f64_n4"]["status"], "met")
        for gate in gates.values():
            self.assertFalse(gate["blocking"])

    def test_ratio_is_tenferro_over_libtorch(self):
        rows = [
            {
                "case_id": "add_f64_n4",
                "backend": "tenferro-rs",
                "op": "add",
                "libtorch_op": "add",
                "at_op": "add",
                "n": 4,
                "samples": 18,
                "median_ns": 1500.0,
            },
            {
                "case_id": "add_f64_n4",
                "backend": "libtorch-cpp",
                "op": "add",
                "libtorch_op": "add",
                "at_op": "add",
                "n": 4,
                "samples": 18,
                "median_ns": 750.0,
            },
        ]
        ratio = self.module.ratio_rows(rows)
        self.assertEqual(len(ratio), 1)
        self.assertAlmostEqual(ratio[0]["ratio"], 2.0)
        gates = self.module.gate_rows(ratio)
        host = {
            "hostname": "h",
            "cpu_model": "cpu",
            "scaling_governors": ["powersave"],
            "scaling_drivers": ["intel_pstate"],
            "boost": "disabled",
        }
        metadata = {
            "cpu": 0,
            "tenferro_commit": "a",
            "torch_version": "b",
            "samples_per_process": 9,
            "rounds": 2,
        }
        report = self.module.render_report(ratio, gates, host, metadata, ROOT / "run")
        self.assertIn("| 4 | 1500.0 | 750.0 | 2.00× | 18 |", report)
        self.assertIn("report-only", report)

    def test_reference_only_row_has_no_ratio(self):
        rows = [
            {
                "case_id": "empty_alloc_f64_n4",
                "backend": "libtorch-cpp",
                "op": "empty_alloc",
                "libtorch_op": "empty",
                "at_op": "empty",
                "n": 4,
                "samples": 18,
                "median_ns": 900.0,
            }
        ]
        ratio = self.module.ratio_rows(rows)
        self.assertEqual(len(ratio), 1)
        self.assertIsNone(ratio[0]["tenferro_ns"])
        self.assertIsNone(ratio[0]["ratio"])
        self.assertEqual(ratio[0]["libtorch_ns"], 900.0)


class TorchDirPrecedenceTest(unittest.TestCase):
    def setUp(self):
        self.module = load_script()

    def resolve(self, explicit, env):
        with mock.patch.dict(os.environ, env, clear=True):
            return self.module.torch_dir(explicit)

    def test_flag_beats_runner_variable_and_bare_torch_dir(self):
        got = self.resolve(
            "/flag",
            {self.module.TORCH_DIR_ENV: "/runner", "Torch_DIR": "/bare"},
        )
        self.assertEqual(got, Path("/flag").resolve())

    def test_runner_variable_beats_bare_torch_dir(self):
        got = self.resolve(
            None, {self.module.TORCH_DIR_ENV: "/runner", "Torch_DIR": "/bare"}
        )
        self.assertEqual(got, Path("/runner").resolve())

    def test_bare_torch_dir_is_ignored(self):
        with mock.patch.dict("sys.modules", {"torch": None}):
            with self.assertRaises(self.module.RunError):
                self.resolve(None, {"Torch_DIR": "/bare"})

    def test_missing_torch_is_a_declared_omission_not_a_failure(self):
        with mock.patch.dict("sys.modules", {"torch": None}):
            with self.assertRaises(self.module.LibTorchUnavailable):
                self.resolve(None, {})


class OmissionRowTest(unittest.TestCase):
    def setUp(self):
        self.module = load_script()

    def test_omission_is_a_skipped_row_with_a_reason_and_no_samples(self):
        import json
        import tempfile

        _, cases = self.module.load_plan()
        host = {
            "hostname": "h",
            "cpu_model": "cpu",
            "scaling_governors": ["powersave"],
            "scaling_drivers": ["intel_pstate"],
            "boost": "disabled",
        }
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "20260101T000000Z"
            omission = self.module.write_omission(run_dir, cases, "torch is not importable", host)
            document = json.loads((run_dir / "omissions.json").read_text())
        self.assertEqual(document["status"], "skipped")
        self.assertEqual(document["backend"], "libtorch-cpp")
        self.assertTrue(document["reason"].strip())
        self.assertFalse(document["counts_as_coverage"])
        self.assertEqual(len(document["cases"]), 40)
        self.assertEqual(omission, document)
        self.assertNotIn("samples_ns", json.dumps(document))


class OmissionExitTest(unittest.TestCase):
    def test_main_exits_zero_with_a_declared_omission(self):
        module = load_script()
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            argv = [
                "--output-dir",
                str(Path(directory) / "run"),
                "--ops",
                "add",
                "--sizes",
                "4",
            ]
            with mock.patch.dict("sys.modules", {"torch": None}), mock.patch.object(
                module.sys, "argv", ["benchmark_libtorch_reference.py", *argv]
            ):
                code = module.main()
            self.assertEqual(code, 0)
            document = (Path(directory) / "run" / "omissions.json").read_text()
        self.assertIn('"status": "skipped"', document)


if __name__ == "__main__":
    unittest.main()
