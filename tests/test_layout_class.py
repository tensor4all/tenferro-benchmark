"""Strict tests for layout_class pairing, run.yaml metadata, formatters, and torch.amin/amax (#626)."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import benchmark_perf_issues
import format_cpu_ops_results
import format_gpu_public_api_results
import generate_dashboard
import gpu_public_api_ops
import layout_class
import public_api_followups
import report_summary
import superseded_rows
import validate_benchmark_suite
from result_status import SUPERSEDED_STATUS, case_outcomes


class LayoutClassPolicyTests(unittest.TestCase):
    """All checked-in axis-specific suites declare paired, layout-consistent classes."""

    def test_checked_in_gpu_and_perf_issue_suites_pass_validation(self) -> None:
        suite_paths = [
            ROOT / "benchmarks/gpu/nn.yaml",
            ROOT / "benchmarks/gpu/isolated_ops.yaml",
            ROOT / "benchmarks/gpu/structural.yaml",
            ROOT / "benchmarks/gpu/reuse_contraction.yaml",
            ROOT / "benchmarks/gpu/perf_issues.yaml",
            ROOT / "benchmarks/cpu/perf_issues.yaml",
        ]
        for path in suite_paths:
            suite = yaml.safe_load(path.read_text(encoding="utf-8"))
            errors = layout_class.check_suite(suite, ROOT)
            self.assertEqual(errors, [], f"{path.name}: {errors}")

    def test_gpu_suites_have_both_classes_for_every_axis_specific_case(self) -> None:
        for name in ("gpu_nn.json", "gpu_isolated_ops.json", "gpu_structural.json", "gpu_reuse_contraction.json"):
            data = json.loads((ROOT / "data/instances" / name).read_text(encoding="utf-8"))
            cases = data["cases"] if isinstance(data, dict) else data
            axis_cases = [c for c in cases if layout_class.is_gpu_axis_specific(c)]
            self.assertGreater(len(axis_cases), 0, name)
            self.assertEqual(len(axis_cases) % 2, 0, f"{name} must pair contiguous_axis and strided_axis")
            for case in axis_cases:
                cls = case.get("layout_class")
                self.assertIn(cls, layout_class.LAYOUT_CLASSES, case["id"])
                self.assertEqual(layout_class.infer_from_case_id(case["id"]), cls, case["id"])
                self.assertEqual(layout_class.check_gpu_case(case), [], case["id"])
            self.assertEqual(
                layout_class.check_paired_classes(cases, predicate=layout_class.is_gpu_axis_specific),
                [],
                name,
            )

    def test_perf_issues_fft_cases_have_both_classes_and_native_axes(self) -> None:
        cases = json.loads((ROOT / "data/instances/perf_issues.json").read_text(encoding="utf-8"))
        fft_cases = [c for c in cases if c.get("kind") == "fft_axis_c2c"]
        by_id = {c["id"]: c for c in fft_cases}
        self.assertEqual(
            set(by_id),
            {
                "fft_contiguous_axis_c64_fft-executor_n128",
                "fft_contiguous_axis_c64_pytorch_n128",
                "fft_strided_axis_c64_fft-executor_n128",
                "fft_strided_axis_c64_pytorch_n128",
            },
        )
        self.assertEqual(by_id["fft_contiguous_axis_c64_fft-executor_n128"]["params"]["axis"], 0)
        self.assertEqual(by_id["fft_contiguous_axis_c64_pytorch_n128"]["params"]["axis"], 2)
        self.assertEqual(by_id["fft_strided_axis_c64_fft-executor_n128"]["params"]["axis"], 2)
        self.assertEqual(by_id["fft_strided_axis_c64_pytorch_n128"]["params"]["axis"], 0)
        for case in fft_cases:
            self.assertEqual(layout_class.check_perf_issue_case(case), [], case["id"])

    def test_gpu_perf_issues_gather_cases_pair_classes_and_native_axes(self) -> None:
        cases = json.loads((ROOT / "data/instances/gpu_perf_issues.json").read_text(encoding="utf-8"))
        gather_cases = [c for c in cases if c.get("kind") == "gather_single_axis"]
        self.assertEqual(len(gather_cases), 4)
        for case in gather_cases:
            self.assertEqual(layout_class.check_gpu_perf_issue_case(case), [], case["id"])
        self.assertEqual(
            layout_class.check_paired_classes(
                cases, predicate=lambda c: c.get("kind") == "gather_single_axis"),
            [],
        )

    def test_rejects_missing_layout_class_on_axis_specific_case(self) -> None:
        bad = {
            "id": "reduce_sum_f64_n1048576",
            "op": "reduce_sum",
            "dtype": "f64",
            "shape": [1024, 1024],
            "axis": 1,
        }
        errors = layout_class.check_gpu_case(bad)
        self.assertTrue(any("lacks valid layout_class" in e for e in errors), errors)

    def test_rejects_layout_class_missing_from_case_id(self) -> None:
        bad = {
            "id": "softmax_f64_n1048576",
            "op": "softmax",
            "dtype": "f64",
            "shape": [1024, 1024],
            "layout_class": "contiguous_axis",
            "axis_by_layout": {"col_major": 0, "row_major": 1},
        }
        errors = layout_class.check_gpu_case(bad)
        self.assertTrue(any("missing from its case id" in e for e in errors), errors)

    def test_rejects_axis_contradicting_native_layout(self) -> None:
        # Both col_major and row_major given logical axis=1: col_major axis 1 is strided, not contiguous!
        bad_reduction = {
            "id": "reduce_sum_contiguous_axis_f64_n1048576",
            "op": "reduce_sum",
            "dtype": "f64",
            "shape": [1024, 1024],
            "layout_class": "contiguous_axis",
            "axis_by_layout": {"col_major": 1, "row_major": 1},
        }
        errors = layout_class.check_gpu_case(bad_reduction)
        self.assertTrue(any("col_major" in e and "contradicts" in e for e in errors), errors)

        # Slice-copy op (concatenate): outermost axis is contiguous (col_major=1, row_major=0).
        bad_concat = {
            "id": "concatenate_contiguous_axis_f64_n1048576",
            "op": "concatenate",
            "dtype": "f64",
            "shape": [1024, 512],
            "layout_class": "contiguous_axis",
            "axis_by_layout": {"col_major": 0, "row_major": 0},
        }
        errors = layout_class.check_gpu_case(bad_concat)
        self.assertTrue(any("col_major" in e and "contradicts" in e for e in errors), errors)

        # Transposed-read reduction: tenferro transposed view is row-major (axis 1 contiguous),
        # PyTorch transposed view is col-major (axis 0 contiguous), JAX is native row-major (axis 1 contiguous).
        bad_strided_read = {
            "id": "reduce_sum_strided_read_contiguous_axis_f64_n1048576",
            "op": "strided_read",
            "read_op": "reduce_sum",
            "dtype": "f64",
            "shape": [1024, 1024],
            "layout_class": "contiguous_axis",
            "axis_by_layout": {"col_major": 0, "row_major": 1, "jax": 0},
        }
        errors = layout_class.check_gpu_case(bad_strided_read)
        self.assertEqual(len(errors), 3, errors)

    def test_rejects_unpaired_layout_class(self) -> None:
        only_one = [
            {
                "id": "softmax_contiguous_axis_f64_n1048576",
                "op": "softmax",
                "dtype": "f64",
                "shape": [1024, 1024],
                "layout_class": "contiguous_axis",
                "axis_by_layout": {"col_major": 0, "row_major": 1},
            }
        ]
        errors = layout_class.check_paired_classes(only_one, predicate=layout_class.is_gpu_axis_specific)
        self.assertTrue(any("missing layout_class" in e and "strided_axis" in e for e in errors), errors)

    def test_rejects_dot_general_contradicting_layout_class(self) -> None:
        # In row-major [16, 16, 4] with batch=[2], matrix axes (0, 1) have strides (64, 4) -> neither is stride 1!
        bad_batch = {
            "id": "dot_general_batch_contiguous_axis_f64_s16",
            "op": "dot_general_axes",
            "variant": "batch",
            "dtype": "f64",
            "shape": [16, 16, 4],
            "layout_class": "contiguous_axis",
            "dot_by_layout": {
                "col_major": {
                    "lhs_shape": [16, 16, 4],
                    "rhs_shape": [16, 16, 4],
                    "lhs_contracting_dims": [1],
                    "rhs_contracting_dims": [0],
                    "lhs_batch_dims": [2],
                    "rhs_batch_dims": [2],
                },
                "row_major": {
                    "lhs_shape": [16, 16, 4],
                    "rhs_shape": [16, 16, 4],
                    "lhs_contracting_dims": [1],
                    "rhs_contracting_dims": [0],
                    "lhs_batch_dims": [2],
                    "rhs_batch_dims": [2],
                },
            },
        }
        errors = layout_class.check_gpu_case(bad_batch)
        self.assertTrue(any("row_major" in e and "unit-stride matrix axis" in e for e in errors), errors)

    def test_rejects_fft_perf_issue_contradicting_native_layout(self) -> None:
        # PyTorch is row-major: dim=0 is stride n^2 (strided), NOT contiguous_axis!
        bad_fft = {
            "id": "fft_contiguous_axis_c64_pytorch_n128",
            "kind": "fft_axis_c2c",
            "backend": "pytorch-cpu",
            "layout_class": "contiguous_axis",
            "params": {"n": 128, "axis": 0, "layout_class": "contiguous_axis"},
        }
        errors = layout_class.check_perf_issue_case(bad_fft)
        self.assertTrue(any("contradicts" in e and "expected 2" in e for e in errors), errors)


class CpuPublicApiAndAminAmaxTests(unittest.TestCase):
    """CPU runners pair layout classes and use torch.amin/amax instead of torch.min/max."""

    def test_pytorch_cpu_reductions_use_amin_amax_and_match_numpy(self) -> None:
        src = (SCRIPTS / "benchmark_cpu_public_api_python.py").read_text(encoding="utf-8")
        self.assertIn("torch.amax(", src)
        self.assertIn("torch.amin(", src)
        self.assertNotIn("torch.max(matrix_2d", src)
        self.assertNotIn("torch.min(matrix_2d", src)

        for name in (
            "reduce_sum_contiguous_axis",
            "reduce_sum_strided_axis",
            "reduce_prod_contiguous_axis",
            "reduce_prod_strided_axis",
            "reduce_max_contiguous_axis",
            "reduce_max_strided_axis",
            "reduce_min_contiguous_axis",
            "reduce_min_strided_axis",
            "reduce_sum_squares_contiguous_axis",
            "reduce_sum_squares_strided_axis",
            "masked_log_softmax_contiguous_axis",
            "masked_log_softmax_strided_axis",
        ):
            self.assertIn(f'"{name}"', src, f"missing {name} in benchmark_cpu_public_api_python.py")

        import torch

        rng = np.random.default_rng(626)
        arr = rng.standard_normal((16, 12)).astype(np.float64)
        t = torch.from_numpy(arr)
        np.testing.assert_allclose(torch.amax(t, dim=1).numpy(), np.max(arr, axis=1))
        np.testing.assert_allclose(torch.amax(t, dim=0).numpy(), np.max(arr, axis=0))
        np.testing.assert_allclose(torch.amin(t, dim=1).numpy(), np.min(arr, axis=1))
        np.testing.assert_allclose(torch.amin(t, dim=0).numpy(), np.min(arr, axis=0))

    def test_cpu_runners_declare_matching_paired_case_ids(self) -> None:
        expected_neural = {
            "reduce_mean_contiguous_axis",
            "reduce_mean_strided_axis",
            "softmax_contiguous_axis",
            "softmax_strided_axis",
            "log_softmax_contiguous_axis",
            "log_softmax_strided_axis",
            "masked_softmax_contiguous_axis",
            "masked_softmax_strided_axis",
            "layer_norm_contiguous_axis",
            "layer_norm_strided_axis",
            "rms_norm_contiguous_axis",
            "rms_norm_strided_axis",
            "take_along_axis_contiguous_axis",
            "take_along_axis_strided_axis",
        }
        pytorch_names = {row[1] for row in public_api_followups.cases("pytorch", shapes=((8, 4),))}
        jax_names = {row[1] for row in public_api_followups.cases("jax", shapes=((8, 4),))}
        self.assertTrue(expected_neural.issubset(pytorch_names), expected_neural - pytorch_names)
        self.assertTrue(expected_neural.issubset(jax_names), expected_neural - jax_names)

        rust_followups = (ROOT / "src/bin/benchmark_cpu_public_api/followups.rs").read_text(encoding="utf-8")
        for name in expected_neural:
            self.assertIn(f'"{name}"', rust_followups, f"missing {name} in followups.rs")

        for filename in (
            "scripts/benchmark_cpu_public_api_jax.py",
            "scripts/benchmark_cpu_public_api_julia.jl",
            "src/bin/benchmark_cpu_public_api.rs",
        ):
            text = (ROOT / filename).read_text(encoding="utf-8")
            for op in ("reduce_sum", "reduce_prod", "reduce_max", "reduce_min"):
                for cls in layout_class.LAYOUT_CLASSES:
                    self.assertIn(f"{op}_{cls}", text, f"missing {op}_{cls} in {filename}")

    def test_pytorch_strided_and_contiguous_neural_followups_match_references(self) -> None:
        # Execute setup + run + validate for every paired neural followup on fixed inputs.
        rows = public_api_followups.cases("pytorch", shapes=((16, 8),))
        by_name = {row[1]: row for row in rows}
        for name in (
            "reduce_mean_contiguous_axis",
            "reduce_mean_strided_axis",
            "softmax_contiguous_axis",
            "softmax_strided_axis",
            "log_softmax_contiguous_axis",
            "log_softmax_strided_axis",
            "layer_norm_contiguous_axis",
            "layer_norm_strided_axis",
            "rms_norm_contiguous_axis",
            "rms_norm_strided_axis",
            "take_along_axis_contiguous_axis",
            "take_along_axis_strided_axis",
        ):
            _suite, _name, _dtype, _shape, note, prepared = by_name[name]
            cls = layout_class.infer_from_case_id(name)
            self.assertIn(f"layout_class={cls}", note)
            self.assertIsNotNone(prepared, name)
            prepared.prepare()
            prepared.validate()

    def test_gpu_public_api_ops_paired_axis_consistency(self) -> None:
        import jax
        import jax.numpy as jnp
        import torch

        jax.config.update("jax_enable_x64", True)

        cases = [
            {
                "id": "softmax_contiguous_axis_f64_n32",
                "op": "softmax",
                "dtype": "f64",
                "n": 32,
                "shape": [4, 8],
                "layout_class": "contiguous_axis",
                "axis_by_layout": {"col_major": 0, "row_major": 1},
                "axis": 1,
            },
            {
                "id": "softmax_strided_axis_f64_n32",
                "op": "softmax",
                "dtype": "f64",
                "n": 32,
                "shape": [4, 8],
                "layout_class": "strided_axis",
                "axis_by_layout": {"col_major": 1, "row_major": 0},
                "axis": 0,
            },
            {
                "id": "layer_norm_strided_axis_f64_n32",
                "op": "layer_norm",
                "dtype": "f64",
                "n": 32,
                "shape": [4, 8],
                "layout_class": "strided_axis",
                "axis_by_layout": {"col_major": 1, "row_major": 0},
                "axis": 0,
                "eps": 1e-5,
            },
            {
                "id": "rms_norm_strided_axis_f64_n32",
                "op": "rms_norm",
                "dtype": "f64",
                "n": 32,
                "shape": [4, 8],
                "layout_class": "strided_axis",
                "axis_by_layout": {"col_major": 1, "row_major": 0},
                "axis": 0,
                "eps": 1e-5,
            },
            {
                "id": "reduce_sum_strided_read_contiguous_axis_f64_n32",
                "op": "reduce_sum_strided_read",
                "read_op": "reduce_sum",
                "dtype": "f64",
                "n": 32,
                "shape": [4, 8],
                "layout_class": "contiguous_axis",
                "axis_by_layout": {"col_major": 1, "row_major": 0, "jax": 1},
            },
            {
                "id": "reduce_sum_strided_read_strided_axis_f64_n32",
                "op": "reduce_sum_strided_read",
                "read_op": "reduce_sum",
                "dtype": "f64",
                "n": 32,
                "shape": [4, 8],
                "layout_class": "strided_axis",
                "axis_by_layout": {"col_major": 0, "row_major": 1, "jax": 0},
            },
        ]
        for case in cases:
            inputs, expected = gpu_public_api_ops.fixtures(case, np.float64)
            torch_inputs = [torch.from_numpy(a.copy()) for a in inputs]
            op_fn = gpu_public_api_ops.torch_operation(torch, case, torch_inputs, verify_only=True)
            out = op_fn()
            arr = out.numpy() if isinstance(out, torch.Tensor) else np.asarray(out)
            if case["op"] in ("layer_norm", "rms_norm") and case["layout_class"] == "strided_axis":
                arr = arr.T
            np.testing.assert_allclose(arr, expected, rtol=1e-10, atol=1e-10, err_msg=f"torch {case['id']}")
            if case["op"] != "rms_norm":
                jax_inputs = [jnp.asarray(a) for a in gpu_public_api_ops.prepare_jax_inputs(case, inputs)]
                jax_fn = gpu_public_api_ops.jax_operation(jax, jnp, case)
                jax_out = np.asarray(jax_fn(*jax_inputs))
                np.testing.assert_allclose(jax_out, expected, rtol=1e-10, atol=1e-10, err_msg=f"jax {case['id']}")


class RunYamlAndPublishedRowTests(unittest.TestCase):
    """layout_class appears in run.yaml and published pages; legacy rows stay marked superseded."""

    def test_collect_run_metadata_emits_schema_valid_layout_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run.yaml"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "collect_run_metadata.py"),
                    "--suite-id",
                    "cpu/perf_issues",
                    "--suite-file",
                    str(ROOT / "benchmarks/cpu/perf_issues.yaml"),
                    "--target-profile",
                    "evo2-zen5-16c",
                    "--timestamp",
                    "2026-12-15T00:00:00Z",
                    "--tenferro-commit",
                    "d87a554ba64117525dd5c2415b373f8ebd09891c",
                    "--output",
                    str(out),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            doc = yaml.safe_load(out.read_text(encoding="utf-8"))
            pairing = doc.get("layout_pairing")
            self.assertIsInstance(pairing, dict)
            self.assertEqual(pairing["policy"], "memory_access_pattern")
            self.assertEqual(pairing["classes"], ["contiguous_axis", "strided_axis"])
            self.assertIn("tenferro-rs", pairing["native_layouts"]["col_major"])
            self.assertIn("pytorch", pairing["native_layouts"]["row_major"])
            # Validate against schemas/benchmark-run.schema.json
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "validate_benchmark_suite.py"),
                    "--kind",
                    "run",
                    str(out),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

    def test_gpu_formatter_emits_layout_class_column(self) -> None:
        suite = {
            "suite_id": "gpu/nn",
            "description": "Test layout class GPU table.",
            "backends": ["tenferro-cuda-direct", "pytorch-cuda"],
            "cases": [
                {
                    "id": "softmax_contiguous_axis_f64_n1048576",
                    "op": "softmax",
                    "dtype": "f64",
                    "shape": [1024, 1024],
                    "layout_class": "contiguous_axis",
                },
                {
                    "id": "softmax_strided_axis_f64_n1048576",
                    "op": "softmax",
                    "dtype": "f64",
                    "shape": [1024, 1024],
                    "layout_class": "strided_axis",
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "records.jsonl"
            records = []
            for case in suite["cases"]:
                for backend in suite["backends"]:
                    records.append(
                        {
                            "case_id": case["id"],
                            "backend": backend,
                            "layout_class": case["layout_class"],
                            "status": "ok",
                            "verification": {"max_error_over_tolerance": 0.01},
                            "timing": {"operations_per_sample": 10, "batch_ms": [1.0, 1.0, 1.0]},
                        }
                    )
            jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            md = format_gpu_public_api_results.render(
                suite, [jsonl], {"layout_pairing": layout_class.build_run_layout_pairing("gpu/nn")}, "20261215_000000"
            )
            self.assertIn("| Case | Layout class | tenferro-cuda-direct | pytorch-cuda |", md)
            self.assertIn("| softmax_contiguous_axis_f64_n1048576 | contiguous_axis |", md)
            self.assertIn("| softmax_strided_axis_f64_n1048576 | strided_axis |", md)

    def test_cpu_formatter_shows_layout_class_and_marks_legacy_rows_superseded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "mixed.csv"
            csv_path.write_text(
                "\n".join(
                    [
                        "suite,benchmark,dtype,threads,shape,backend,median_ms,iqr_ms,status,notes",
                        "cpu/elementwise_reduction,reduce_sum_axis0,f64,4,2048x2048,tenferro-direct,1.2,0.1,ok,",
                        "cpu/elementwise_reduction,reduce_sum_axis0,f64,4,2048x2048,pytorch-cpu,2.4,0.1,ok,",
                        "cpu/elementwise_reduction,reduce_sum_contiguous_axis,f64,4,2048x2048,tenferro-direct,1.1,0.1,ok,layout_class=contiguous_axis",
                        "cpu/elementwise_reduction,reduce_sum_contiguous_axis,f64,4,2048x2048,pytorch-cpu,1.0,0.1,ok,layout_class=contiguous_axis",
                        "cpu/elementwise_reduction,reduce_sum_strided_axis,f64,4,2048x2048,tenferro-direct,3.1,0.1,ok,layout_class=strided_axis",
                        "cpu/elementwise_reduction,reduce_sum_strided_axis,f64,4,2048x2048,pytorch-cpu,3.0,0.1,ok,layout_class=strided_axis",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            md = format_cpu_ops_results.format_table([csv_path])
            self.assertIn("| suite | benchmark | layout_class | dtype | threads | shape |", md)
            self.assertIn("| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis |", md)
            self.assertIn("| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis |", md)
            self.assertIn("1.200 ± 0.100 (superseded)", md)
            self.assertIn("## Superseded rows", md)

            doc = format_cpu_ops_results.build_summary([csv_path], suite_id="cpu/public_api")
            rows_by_case = {}
            for r in doc["rows"]:
                rows_by_case.setdefault(r["case"], []).append(r)

            # Legacy row kept with original median, marked superseded, not failed.
            for r in rows_by_case["reduce_sum_axis0"]:
                self.assertEqual(r["status"], SUPERSEDED_STATUS)
                self.assertIsNotNone(r["median"])
                self.assertEqual(r["superseded_ref"], "tenferro-benchmark#626")
                self.assertFalse(generate_dashboard.is_tenferro_anomaly(r))
                self.assertEqual(generate_dashboard.non_ok_label(r), "superseded")
            # New paired rows carry layout_class and status=ok.
            for r in rows_by_case["reduce_sum_contiguous_axis"]:
                self.assertEqual(r["status"], "ok")
                self.assertEqual(r["layout_class"], "contiguous_axis")
            for r in rows_by_case["reduce_sum_strided_axis"]:
                self.assertEqual(r["status"], "ok")
                self.assertEqual(r["layout_class"], "strided_axis")
            outcomes = case_outcomes(doc["rows"])
            self.assertEqual(outcomes["failed"]["count"], 0)

    def test_dashboard_renders_layout_class_column_and_keeps_superseded_without_ratio(self) -> None:
        doc = {
            "schema_version": 2,
            "target_profile": "nvidia-gpu",
            "suite_id": "gpu/nn",
            "timestamp": "2026-12-15T00:00:00Z",
            "tenferro_commit": "0" * 40,
            "hardware": {"gpu": "NVIDIA A100"},
            "unit": "us",
            "rows": [
                {
                    "case": "softmax_f64_n1048576",
                    "backend": "tenferro-cuda-direct",
                    "median": 90.0,
                    "iqr": 0.1,
                    "status": SUPERSEDED_STATUS,
                    "reason": "tenferro-benchmark#626: superseded",
                    "verified": True,
                },
                {
                    "case": "softmax_f64_n1048576",
                    "backend": "pytorch-cuda",
                    "median": 16.0,
                    "iqr": 0.1,
                    "status": SUPERSEDED_STATUS,
                    "reason": "tenferro-benchmark#626: superseded",
                    "verified": True,
                },
                {
                    "case": "softmax_contiguous_axis_f64_n1048576",
                    "backend": "tenferro-cuda-direct",
                    "median": 20.0,
                    "iqr": 0.1,
                    "status": "ok",
                    "verified": True,
                    "layout_class": "contiguous_axis",
                },
                {
                    "case": "softmax_contiguous_axis_f64_n1048576",
                    "backend": "pytorch-cuda",
                    "median": 16.0,
                    "iqr": 0.1,
                    "status": "ok",
                    "verified": True,
                    "layout_class": "contiguous_axis",
                },
            ],
        }
        cases = [
            generate_dashboard.CaseView(
                case="softmax_f64_n1048576",
                group="",
                regime="throughput",
                runs=15,
                rows=doc["rows"][:2],
            ),
            generate_dashboard.CaseView(
                case="softmax_contiguous_axis_f64_n1048576",
                group="",
                regime="throughput",
                runs=15,
                rows=doc["rows"][2:],
            ),
        ]
        html_table = generate_dashboard.render_case_table(doc, "gpu/nn", None, {}, cases)
        self.assertIn("<th>layout class</th>", html_table)
        self.assertIn("<td><code>contiguous_axis</code></td>", html_table)
        self.assertIn('<span class="fail">superseded</span>', html_table)
        # Superseded row produces no cross-layout ratio.
        sup_ratio = generate_dashboard.case_ratio_row(cases[0], "gpu/nn", {}, generate_dashboard.case_rows(doc))
        self.assertEqual(sup_ratio["contenders"], [])

    def test_published_pages_preserve_superseded_legacy_rows(self) -> None:
        checks = [
            ("evo2-zen5-16c", "cpu/public_api", "reduce_sum_axis0"),
            ("evo2-zen5-16c", "cpu/public_api", "softmax"),
            ("evo2-zen5-16c", "cpu/perf_issues", "fft_axis0_c64_fft-executor_n128"),
            ("nvidia-gpu", "gpu/nn", "softmax_f64_n1048576"),
            ("nvidia-gpu", "gpu/isolated_ops", "reduce_sum_f64_n1048576"),
            ("nvidia-gpu", "gpu/structural", "concatenate_default_f64_n1048576"),
            ("nvidia-gpu", "gpu/reuse_contraction", "dot_general_batch_f64_s256"),
        ]
        for profile, suite_id, case_id in checks:
            summary_path = ROOT / "result" / profile / f"{suite_id}.summary.json"
            md_path = ROOT / "result" / profile / f"{suite_id}.md"
            doc = json.loads(summary_path.read_text(encoding="utf-8"))
            matching = [r for r in doc["rows"] if r["case"] == case_id]
            self.assertGreater(len(matching), 0, (profile, suite_id, case_id))
            ok_or_sup = [r for r in matching if r["status"] == SUPERSEDED_STATUS]
            self.assertGreater(len(ok_or_sup), 0, (profile, suite_id, case_id))
            for r in ok_or_sup:
                self.assertIsNotNone(r["median"], (profile, suite_id, case_id))
                self.assertEqual(r["superseded_ref"], "tenferro-benchmark#626")
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn(case_id, md_text)
            self.assertIn("## Superseded rows", md_text)


if __name__ == "__main__":
    unittest.main()
