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

    def test_every_included_case_has_a_tenferro_and_libtorch_arm(self):
        suite, cases = self.module.load_plan()
        self.assertEqual(suite["suite_id"], "cpu/libtorch_reference")
        self.assertEqual(len(cases), 16)
        self.assertEqual(
            {(case["op"], case["n"]) for case in cases},
            {
                (op, n)
                for op in ("dot_general_into", "add", "scale_real", "reduce_sum_all")
                for n in (2, 4, 8, 16)
            },
        )
        for case in cases:
            self.assertEqual(case["libtorch_op"], case["op"], case["id"])
            self.assertEqual(case["params"]["fixture"], case["fixture"], case["id"])
            self.assertIn(case["at_op"], {"mm_out", "add", "mul", "sum"}, case["id"])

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
        report = self.module.render_report(ratio, host, metadata, ROOT / "run")
        self.assertIn("| 4 | 1500.0 | 750.0 | 2.00× | 18 |", report)


if __name__ == "__main__":
    unittest.main()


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


if __name__ == "__main__":
    unittest.main()
