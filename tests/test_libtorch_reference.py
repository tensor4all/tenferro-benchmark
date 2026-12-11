"""The LibTorch reference plan and its ratio orientation stay consistent."""

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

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

    def test_collect_carries_the_validation_kind_into_the_rows(self):
        case = {
            "id": "empty_alloc_f64_n4",
            "op": "empty_alloc",
            "libtorch_op": "empty",
            "at_op": "empty",
            "n": 4,
            "arms": ["libtorch-cpp"],
        }
        document = {
            "correctness_status": "passed",
            "validation_kind": "metadata",
            "max_rel_error": 0.0,
            "samples": [{"elapsed_ns": 1000, "iterations": 10}],
        }
        with mock.patch.object(self.module, "run_one", return_value=document), \
                mock.patch.object(self.module, "print"):
            records = self.module.collect(
                [case], Path("rust"), Path("cpp"), {},
                cpu=None, rounds=1, warmups=0, samples=1, target_ns=1000,
            )
        self.assertEqual(records[0]["validation_kind"], "metadata")
        rows = self.module.aggregate(records)
        self.assertEqual(rows[0]["validation_kind"], "metadata")
        ratio = self.module.ratio_rows(rows)
        self.assertEqual(ratio[0]["validation_kind"], "metadata")

    def test_a_blocking_gate_above_target_is_a_failure(self):
        row = {"case_id": "dot_general_into_f64_n4", "ratio": 2.0}
        self.assertEqual(self.module.blocking_gate_failures(self.module.gate_rows([row])), [])
        blocking_gate = {
            "case_id": "dot_general_into_f64_n4",
            "op": "dot_general_into",
            "n": 4,
            "max_ratio": 1.5,
            "blocking": True,
        }
        with mock.patch.object(self.module, "REPORT_ONLY_GATES", (blocking_gate,)):
            gates = self.module.gate_rows([row])
        self.assertEqual(gates[0]["note"], self.module.GATE_BLOCKING_NOTE)
        failures = self.module.blocking_gate_failures(gates)
        self.assertEqual([gate["case_id"] for gate in failures],
                         ["dot_general_into_f64_n4"])

    def test_a_blocking_gate_that_is_not_measured_is_a_failure(self):
        self.assertEqual(self.module.blocking_gate_failures(self.module.gate_rows([])), [])
        blocking_gate = {
            "case_id": "dot_general_into_f64_n4",
            "op": "dot_general_into",
            "n": 4,
            "max_ratio": 1.5,
            "blocking": True,
        }
        with mock.patch.object(self.module, "REPORT_ONLY_GATES", (blocking_gate,)):
            unmeasured = self.module.gate_rows([{"case_id": "exp_f64_n4", "ratio": 1.0}])
            met = self.module.gate_rows([{"case_id": "dot_general_into_f64_n4", "ratio": 1.2}])
        self.assertEqual(unmeasured[0]["status"], "not_measured")
        self.assertEqual(
            [gate["case_id"] for gate in self.module.blocking_gate_failures(unmeasured)],
            ["dot_general_into_f64_n4"],
        )
        self.assertEqual(self.module.blocking_gate_failures(met), [])

    def test_missing_blocking_key_defaults_to_report_only(self):
        gate_without_flag = {
            "case_id": "dot_general_into_f64_n4",
            "op": "dot_general_into",
            "n": 4,
            "max_ratio": 1.5,
        }
        with mock.patch.object(self.module, "REPORT_ONLY_GATES", (gate_without_flag,)):
            gates = self.module.gate_rows([{"case_id": "dot_general_into_f64_n4", "ratio": 2.0}])
        self.assertFalse(gates[0]["blocking"])
        gate_row_without_flag = {
            "case_id": "dot_general_into_f64_n4",
            "max_ratio": 1.5,
            "measured_ratio": 2.0,
            "status": "above_target",
        }
        self.assertEqual(self.module.blocking_gate_failures([gate_row_without_flag]), [])
        meta = self.module.gate_run_metadata([gate_row_without_flag])
        self.assertEqual(meta["report_only_gates"], ["dot_general_into_f64_n4"])
        self.assertEqual(meta["blocking_gates"], [])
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
        report = self.module.render_report(
            [], [gate_row_without_flag], host, metadata, ROOT / "run"
        )
        self.assertIn("## tenferro-rs#2769 acceptance rows (report-only)", report)

    def test_gate_run_metadata_tracks_report_only_and_blocking_gates(self):
        default_meta = self.module.gate_run_metadata(self.module.gate_rows([]))
        self.assertEqual(
            default_meta["report_only_gates"],
            ["dot_general_into_f64_n4", "add_f64_n4"],
        )
        self.assertEqual(default_meta["blocking_gates"], [])
        self.assertIn("2 report-only tenferro-rs#2769 rows", default_meta["note"])

        mixed = [
            {"case_id": "dot_general_into_f64_n4", "blocking": True},
            {"case_id": "add_f64_n4", "blocking": False},
        ]
        mixed_meta = self.module.gate_run_metadata(mixed)
        self.assertEqual(mixed_meta["blocking_gates"], ["dot_general_into_f64_n4"])
        self.assertEqual(mixed_meta["report_only_gates"], ["add_f64_n4"])
        self.assertIn("2 tenferro-rs#2769 rows (1 blocking, 1 report-only)", mixed_meta["note"])

        single_blocking = [{"case_id": "dot_general_into_f64_n4", "blocking": True}]
        blocking_meta = self.module.gate_run_metadata(single_blocking)
        self.assertEqual(blocking_meta["blocking_gates"], ["dot_general_into_f64_n4"])
        self.assertEqual(blocking_meta["report_only_gates"], [])
        self.assertIn("1 blocking tenferro-rs#2769 row", blocking_meta["note"])

        empty_meta = self.module.gate_run_metadata([])
        self.assertEqual(empty_meta["blocking_gates"], [])
        self.assertEqual(empty_meta["report_only_gates"], [])
        self.assertIn("no gates configured", empty_meta["note"])

    def test_render_report_switches_wording_and_count_for_blocking_gates(self):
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
        ratio = [
            {
                "case_id": "dot_general_into_f64_n4",
                "op": "dot_general_into",
                "libtorch_op": "dot_general_into",
                "at_op": "mm_out",
                "n": 4,
                "tenferro_ns": 2000.0,
                "libtorch_ns": 1000.0,
                "ratio": 2.0,
                "validation_kind": "numerical",
                "samples": 18,
            }
        ]
        one_blocking = (
            {
                "case_id": "dot_general_into_f64_n4",
                "op": "dot_general_into",
                "n": 4,
                "max_ratio": 1.5,
                "blocking": True,
            },
        )
        with mock.patch.object(self.module, "REPORT_ONLY_GATES", one_blocking):
            report_one = self.module.render_report(
                ratio, self.module.gate_rows(ratio), host, metadata, ROOT / "run"
            )
        self.assertIn("## tenferro-rs#2769 acceptance rows\n", report_one)
        self.assertNotIn("## tenferro-rs#2769 acceptance rows (report-only)", report_one)
        self.assertIn(self.module.GATE_BLOCKING_NOTE, report_one)
        self.assertNotIn(self.module.GATE_NOTE, report_one)
        self.assertIn("This 1 row is the only one that names a threshold; a blocking row", report_one)
        self.assertNotIn("These two rows", report_one)

        mixed = (
            one_blocking[0],
            {
                "case_id": "add_f64_n4",
                "op": "add",
                "n": 4,
                "max_ratio": 1.5,
                "blocking": False,
            },
        )
        with mock.patch.object(self.module, "REPORT_ONLY_GATES", mixed):
            report_mixed = self.module.render_report(
                ratio, self.module.gate_rows(ratio), host, metadata, ROOT / "run"
            )
        self.assertIn("## tenferro-rs#2769 acceptance rows\n", report_mixed)
        self.assertIn("These 2 rows are the only ones that name a threshold; a blocking row", report_mixed)
        self.assertNotIn("These two rows", report_mixed)

        one_report_only = ({**one_blocking[0], "blocking": False},)
        with mock.patch.object(self.module, "REPORT_ONLY_GATES", one_report_only):
            report_ro = self.module.render_report(
                ratio, self.module.gate_rows(ratio), host, metadata, ROOT / "run"
            )
        self.assertIn("## tenferro-rs#2769 acceptance rows (report-only)", report_ro)
        self.assertIn("This 1 row is the only one that names a threshold. It does not fail", report_ro)
        self.assertNotIn("These two rows", report_ro)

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
        self.assertIn("tenferro-rs is column-major and ATen is row-major", report)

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
                "validation_kind": "metadata",
            }
        ]
        ratio = self.module.ratio_rows(rows)
        self.assertEqual(len(ratio), 1)
        self.assertIsNone(ratio[0]["tenferro_ns"])
        self.assertIsNone(ratio[0]["ratio"])
        self.assertEqual(ratio[0]["libtorch_ns"], 900.0)
        self.assertEqual(ratio[0]["validation_kind"], "metadata")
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
        report = self.module.render_report(
            ratio, self.module.gate_rows(ratio), host, metadata, ROOT / "run")
        self.assertIn("| LibTorch validation |", report)
        self.assertIn("| metadata |", report)


class CmakeDiscoveryTest(unittest.TestCase):
    def test_missing_cmake_is_a_run_error_not_an_omission(self):
        import tempfile

        module = load_script()
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(module.shutil, "which", return_value=None), \
                    mock.patch.object(module, "ROOT", Path(directory)):
                with self.assertRaises(module.RunError) as caught:
                    module.find_cmake()
        self.assertNotIsInstance(caught.exception, module.LibTorchUnavailable)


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


class BlockingGateExitTest(unittest.TestCase):
    def _run_main(self, directory, *, extra_argv, gates, tenferro_ns, libtorch_ns):
        module = load_script()
        base = Path(directory)
        rust_bin = base / "perf_issue_case"
        cpp_bin = base / "benchmark_libtorch_reference"
        torch_cmake = base / "Torch"
        run_dir = base / "run"
        rust_bin.write_text("#!/bin/sh\n")
        cpp_bin.write_text("#!/bin/sh\n")
        torch_cmake.mkdir()

        def fake_run_one(command, _env):
            is_rust = str(rust_bin) in command
            return {
                "correctness_status": "passed",
                "validation_kind": None if is_rust else "numerical",
                "max_rel_error": 0.0,
                "samples": [
                    {"elapsed_ns": tenferro_ns if is_rust else libtorch_ns, "iterations": 1}
                ],
            }

        def fake_subprocess_run(command, **kwargs):
            return subprocess.CompletedProcess(command, 0, stdout="deadbeef\n", stderr="")

        argv = [
            "benchmark_libtorch_reference.py",
            "--skip-build",
            "--rust-binary",
            str(rust_bin),
            "--cpp-binary",
            str(cpp_bin),
            "--torch-dir",
            str(torch_cmake),
            "--output-dir",
            str(run_dir),
            "--rounds",
            "1",
            "--samples",
            "1",
            "--warmups",
            "0",
            "--cpu-warmup-seconds",
            "0",
            *extra_argv,
        ]
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(module, "REPORT_ONLY_GATES", gates), \
                mock.patch.object(module, "run_one", side_effect=fake_run_one), \
                mock.patch.object(module.subprocess, "run", side_effect=fake_subprocess_run), \
                mock.patch.object(module.sys, "argv", argv), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = module.main()
        return module, code, stdout.getvalue(), stderr.getvalue(), run_dir

    def test_main_exits_one_when_a_blocking_gate_is_above_target(self):
        gates = (
            {
                "case_id": "dot_general_into_f64_n4",
                "op": "dot_general_into",
                "n": 4,
                "max_ratio": 1.5,
                "blocking": True,
            },
            {
                "case_id": "add_f64_n4",
                "op": "add",
                "n": 4,
                "max_ratio": 1.5,
                "blocking": False,
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            module, code, _stdout, stderr, run_dir = self._run_main(
                directory,
                extra_argv=["--ops", "dot_general_into,add", "--sizes", "4"],
                gates=gates,
                tenferro_ns=2000,
                libtorch_ns=1000,
            )
            self.assertEqual(code, 1)
            self.assertIn(
                "blocking gate dot_general_into_f64_n4 is above target (2.00x > 1.50x)",
                stderr,
            )
            self.assertNotIn("blocking gate add_f64_n4", stderr)
            run_meta = yaml.safe_load((run_dir / "run.yaml").read_text())
            self.assertEqual(run_meta["blocking_gates"], ["dot_general_into_f64_n4"])
            self.assertEqual(run_meta["report_only_gates"], ["add_f64_n4"])
            self.assertIn("1 blocking, 1 report-only", run_meta["note"])
            report = (run_dir / "report.md").read_text()
            self.assertIn("## tenferro-rs#2769 acceptance rows\n", report)
            self.assertIn(module.GATE_BLOCKING_NOTE, report)

    def test_main_exits_one_when_a_blocking_gate_is_not_measured(self):
        gates = (
            {
                "case_id": "dot_general_into_f64_n4",
                "op": "dot_general_into",
                "n": 4,
                "max_ratio": 1.5,
                "blocking": True,
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            _module, code, _stdout, stderr, run_dir = self._run_main(
                directory,
                extra_argv=["--ops", "exp", "--sizes", "4"],
                gates=gates,
                tenferro_ns=1000,
                libtorch_ns=1000,
            )
            self.assertEqual(code, 1)
            self.assertIn(
                "blocking gate dot_general_into_f64_n4 was not measured",
                stderr,
            )
            recorded_gates = json.loads((run_dir / "gates.json").read_text())
            self.assertEqual(recorded_gates[0]["status"], "not_measured")
            self.assertTrue(recorded_gates[0]["blocking"])

    def test_main_exits_zero_when_a_blocking_gate_is_met(self):
        gates = (
            {
                "case_id": "dot_general_into_f64_n4",
                "op": "dot_general_into",
                "n": 4,
                "max_ratio": 1.5,
                "blocking": True,
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            _module, code, _stdout, stderr, _run_dir = self._run_main(
                directory,
                extra_argv=["--ops", "dot_general_into", "--sizes", "4"],
                gates=gates,
                tenferro_ns=1000,
                libtorch_ns=1000,
            )
            self.assertEqual(code, 0)
            self.assertEqual(stderr, "")


if __name__ == "__main__":
    unittest.main()
