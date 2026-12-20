#!/usr/bin/env python3
"""Regression tests for public-API benchmark fixture and report validity."""

from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPD_3_SEED_7 = [
    [1.9408365885416667, -0.010172526041666666, 0.038818359375],
    [-0.010172526041666666, 2.3721516927083335, 0.004475911458333333],
    [0.038818359375, 0.004475911458333333, 2.636800130208333],
]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DenseSpdFixtureTests(unittest.TestCase):
    def test_pytorch_spd_fixture_is_dense_symmetric_positive_definite(self) -> None:
        import torch

        module = load_module(
            "benchmark_cpu_public_api_python",
            ROOT / "scripts" / "benchmark_cpu_public_api_python.py",
        )
        matrix = module.spd(3, 7).get()

        off_diagonal = matrix - torch.diag(torch.diagonal(matrix))
        self.assertGreater(torch.count_nonzero(off_diagonal).item(), 0)
        self.assertTrue(torch.equal(matrix, matrix.T))
        self.assertGreater(torch.linalg.eigvalsh(matrix).min().item(), 0.0)
        torch.testing.assert_close(
            matrix,
            torch.tensor(SPD_3_SEED_7, dtype=torch.float64),
            rtol=0.0,
            atol=0.0,
        )

    def test_jax_spd_fixture_is_dense_symmetric_positive_definite(self) -> None:
        import jax
        import jax.numpy as jnp
        import numpy as np

        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_platform_name", "cpu")
        module = load_module(
            "benchmark_cpu_public_api_jax",
            ROOT / "scripts" / "benchmark_cpu_public_api_jax.py",
        )
        matrix = np.asarray(module.spd(3, 7).get())

        off_diagonal = matrix - np.diag(np.diag(matrix))
        self.assertGreater(np.count_nonzero(off_diagonal), 0)
        np.testing.assert_array_equal(matrix, matrix.T)
        self.assertGreater(float(jnp.linalg.eigvalsh(matrix).min()), 0.0)
        np.testing.assert_array_equal(matrix, np.asarray(SPD_3_SEED_7))


class TallLeastSquaresFixtureTests(unittest.TestCase):
    """The `lstsq` row drives GELS, which requires full column rank (#299).

    `tensor_f64` repeats its columns every `2048 / gcd(m * 1837 mod 2048, 2048)`
    columns, so the bare (768, 384) ramp has rank 8 and every backend but the
    rank-revealing ones either errors or returns a residual-1e152 non-solution.
    """

    def test_pytorch_row_solves_to_a_small_solution_at_one_and_eight_threads(self) -> None:
        import torch

        module = load_module(
            "benchmark_cpu_public_api_python",
            ROOT / "scripts" / "benchmark_cpu_public_api_python.py",
        )
        case = next(
            case
            for case in module.make_cases()
            if case[0] == "cpu/linalg_uncovered" and case[1] == "lstsq"
        )
        previous = torch.get_num_threads()
        try:
            for threads in (1, 8):
                with self.subTest(threads=threads):
                    torch.set_num_threads(threads)
                    # The row's own callable, i.e. GELS on the shipped fixture.
                    solution = case[5]()
                    # A rank-deficient draw either raises INFO=345 (8 threads)
                    # or returns a residual-1e152 non-solution (1 thread).
                    self.assertLess(solution.abs().max().item(), 100.0)
        finally:
            torch.set_num_threads(previous)

    def test_pytorch_fixture_has_full_column_rank(self) -> None:
        import torch

        module = load_module(
            "benchmark_cpu_public_api_python",
            ROOT / "scripts" / "benchmark_cpu_public_api_python.py",
        )
        matrix = module.well_conditioned_rect(768, 384, 1).get()
        ramp = module.tensor_f64((768, 384), 1).get()
        diagonal = torch.arange(384)

        self.assertEqual(int(torch.linalg.matrix_rank(matrix).item()), 384)
        self.assertEqual(int(torch.linalg.matrix_rank(ramp).item()), 8)
        delta = matrix - ramp
        boost = delta[diagonal, diagonal]
        self.assertEqual(boost[0].item(), 2.0)
        self.assertEqual(boost[191].item(), 2.0 + 191 / 384)
        off_diagonal = delta.clone()
        off_diagonal[diagonal, diagonal] = 0.0
        self.assertEqual(int(torch.count_nonzero(off_diagonal).item()), 0)

    def test_jax_fixture_has_full_column_rank(self) -> None:
        import jax
        import numpy as np

        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_platform_name", "cpu")
        module = load_module(
            "benchmark_cpu_public_api_jax",
            ROOT / "scripts" / "benchmark_cpu_public_api_jax.py",
        )
        matrix = np.asarray(module.well_conditioned_rect(768, 384, 1).get())

        self.assertEqual(int(np.linalg.matrix_rank(matrix)), 384)
        self.assertFalse(np.array_equal(matrix[:, 0], matrix[:, 8]))

    def test_jax_fixture_matches_the_pytorch_fixture(self) -> None:
        import jax
        import numpy as np

        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_platform_name", "cpu")
        torch_module = load_module(
            "benchmark_cpu_public_api_python",
            ROOT / "scripts" / "benchmark_cpu_public_api_python.py",
        )
        jax_module = load_module(
            "benchmark_cpu_public_api_jax",
            ROOT / "scripts" / "benchmark_cpu_public_api_jax.py",
        )
        # XLA rewrites `j / n` into a multiplication by the reciprocal, so the
        # diagonal boost can differ by one ULP; the ramp part is exact.
        np.testing.assert_allclose(
            np.asarray(jax_module.well_conditioned_rect(768, 384, 1).get()),
            torch_module.well_conditioned_rect(768, 384, 1).get().numpy(),
            rtol=0.0,
            atol=1e-15,
        )


class PlausibilityReportTests(unittest.TestCase):
    def test_report_flags_cells_more_than_ten_times_faster_than_row_reference(
        self,
    ) -> None:
        formatter = load_module(
            "format_cpu_ops_results",
            ROOT / "scripts" / "format_cpu_ops_results.py",
        )
        rows = [
            {
                "suite": "cpu/linalg_uncovered",
                "benchmark": "eigvalsh",
                "dtype": "f64",
                "threads": "1",
                "shape": "512x512",
                "backend": backend,
                "median_ms": median,
                "iqr_ms": "0.01",
                "status": "ok",
            }
            for backend, median in (
                ("tenferro-eager", "7.824"),
                ("tenferro-trace", "0.228"),
                ("pytorch-cpu", "0.282"),
                ("jax-cpu", "8.050"),
            )
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            report = formatter.format_table([path])

        self.assertIn("## Cross-Backend Spread Audit", report)
        self.assertIn("## Physical Bound Audit", report)
        self.assertIn("tenferro-trace", report)
        self.assertIn("pytorch-cpu", report)
        self.assertIn("35.3x faster", report)
        self.assertNotIn("tenferro-eager` is", report)

    def test_physical_bound_flags_implausible_row_without_backend_spread(self) -> None:
        formatter = load_module(
            "format_cpu_ops_results_physical",
            ROOT / "scripts" / "format_cpu_ops_results.py",
        )
        rows = [
            {
                "suite": "cpu/linalg_uncovered",
                "benchmark": "eigvalsh",
                "dtype": "f64",
                "threads": "1",
                "shape": "512x512",
                "backend": backend,
                "median_ms": "0.100",
                "iqr_ms": "0.01",
                "status": "ok",
            }
            for backend in (
                "tenferro-eager",
                "tenferro-trace",
                "pytorch-cpu",
                "jax-cpu",
            )
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            report = formatter.format_table([path])

        self.assertIn("## Physical Bound Audit", report)
        self.assertIn("134217728 estimated FLOPs", report)
        self.assertIn("1342.2 GFLOP/s", report)
        self.assertIn("No cross-backend spread above 10x was detected.", report)

    def test_byte_bound_only_applies_to_known_full_touch_operations(self) -> None:
        formatter = load_module(
            "format_cpu_ops_results_bytes",
            ROOT / "scripts" / "format_cpu_ops_results.py",
        )
        rows = [
            {
                "suite": suite,
                "benchmark": benchmark,
                "dtype": "f64",
                "threads": "1",
                "shape": shape,
                "backend": "tenferro-eager",
                "median_ms": "0.001",
                "iqr_ms": "0.0",
                "status": "ok",
            }
            for suite, benchmark, shape in (
                ("cpu/structural_shape", "transpose", "100000000"),
                ("cpu/structural_shape", "extract_diagonal", "8192x8192"),
            )
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            report = formatter.format_table([path])

        physical = report.split("## Physical Bound Audit", 1)[1]
        self.assertIn("cpu/structural_shape/transpose", physical)
        self.assertIn("800000000 minimum logical bytes", physical)
        self.assertIn("800000.0 GB/s", physical)
        self.assertNotIn("extract_diagonal", physical)

    def test_physical_bound_covers_public_api_compute_classes(self) -> None:
        formatter = load_module(
            "format_cpu_ops_results_compute_classes",
            ROOT / "scripts" / "format_cpu_ops_results.py",
        )
        workloads = (
            ("cpu/einsum_concrete", "einsum_ij_jk_ik", "f64", "1024x1024"),
            ("cpu/complex", "dot_general", "c64", "640x640"),
            (
                "cpu/linalg_uncovered",
                "triangular_solve",
                "f64",
                "4096x4096,rhs=64",
            ),
            ("cpu/linalg_uncovered", "norm_fro", "f64", "2048x2048"),
        )
        timings = {
            (suite, benchmark, dtype, "1", shape): {
                backend: 0.001
                for backend in (
                    "tenferro-eager",
                    "tenferro-trace",
                    "pytorch-cpu",
                    "jax-cpu",
                )
            }
            for suite, benchmark, dtype, shape in workloads
        }

        findings = "\n".join(formatter.physical_bound_findings(timings))

        for _suite, benchmark, _dtype, _shape in workloads:
            self.assertIn(f"/{benchmark}`", findings)
        self.assertIn("1073741824 estimated FLOPs", findings)
        self.assertIn("262144000 estimated FLOPs", findings)
        self.assertIn("536870912 estimated FLOPs", findings)
        self.assertIn("4194304 estimated FLOPs", findings)

    def test_shape_parser_handles_outputs_rhs_and_concatenation(self) -> None:
        formatter = load_module(
            "format_cpu_ops_results_shape_specs",
            ROOT / "scripts" / "format_cpu_ops_results.py",
        )

        solve = formatter.parse_workload_shape("4096x4096,rhs=64")
        broadcast = formatter.parse_workload_shape("8192x1 -> 8192x4096")
        concatenate = formatter.parse_workload_shape("1048576+1048576")

        self.assertEqual(solve.primary, (4096, 4096))
        self.assertEqual(solve.output, (4096, 4096))
        self.assertEqual(solve.rhs, 64)
        self.assertEqual(broadcast.primary, (8192, 1))
        self.assertEqual(broadcast.output, (8192, 4096))
        self.assertEqual(concatenate.primary, (2_097_152,))
        self.assertEqual(concatenate.output, (2_097_152,))

    def test_public_api_materialization_uses_output_byte_lower_bound(self) -> None:
        formatter = load_module(
            "format_cpu_ops_results_materialization",
            ROOT / "scripts" / "format_cpu_ops_results.py",
        )
        key = (
            "cpu/structural_shape",
            "broadcast_in_dim",
            "f64",
            "1",
            "8192x1 -> 8192x4096",
        )
        timings = {key: {"tenferro-eager": 0.001}}

        findings = "\n".join(formatter.physical_bound_findings(timings))

        self.assertIn("268435456 minimum logical bytes", findings)

    def test_slice_bound_uses_declared_output_extent(self) -> None:
        formatter = load_module(
            "format_cpu_ops_results_slice_output",
            ROOT / "scripts" / "format_cpu_ops_results.py",
        )
        workload = formatter.parse_workload_shape("4194304 -> 2096128")

        bytes_moved = formatter.estimated_minimum_bytes(
            "cpu/indexing_layout",
            "slice",
            workload,
            8,
            0,
        )

        self.assertEqual(bytes_moved, 2_096_128 * 8)

    def test_full_public_api_report_has_models_except_metadata_only_views(self) -> None:
        formatter = load_module(
            "format_cpu_ops_results_full_suite",
            ROOT / "scripts" / "format_cpu_ops_results.py",
        )
        report = ROOT / "result" / "mac-cpu" / "cpu" / "public_api.md"
        workloads: set[tuple[str, str, str, str]] = set()
        required_columns = ("suite", "benchmark", "dtype", "threads", "shape")
        columns: dict[str, int] = {}
        for line in report.read_text().splitlines():
            if not line.startswith(("| suite |", "| cpu/")):
                continue
            fields = [field.strip() for field in line.strip("|").split("|")]
            if line.startswith("| suite |"):
                columns = {name: index for index, name in enumerate(fields)}
                missing = set(required_columns) - columns.keys()
                self.assertFalse(missing, f"Missing report columns: {sorted(missing)}")
                continue
            self.assertTrue(columns, "CPU row appears before the report header")
            suite, benchmark, dtype, _threads, shape = (
                fields[columns[name]] for name in required_columns
            )
            workloads.add((suite, benchmark.strip("`"), dtype, shape.strip("`")))

        unmodeled = []
        for suite, benchmark, dtype, shape in workloads:
            workload = formatter.parse_workload_shape(shape)
            dtype_bytes = formatter.DTYPE_BYTES.get(dtype)
            self.assertIsNotNone(workload, (suite, benchmark, shape))
            self.assertIsNotNone(dtype_bytes, (suite, benchmark, dtype))
            flops = formatter.estimated_flops(benchmark, workload)
            bytes_moved = formatter.estimated_minimum_bytes(
                suite,
                benchmark,
                workload,
                dtype_bytes,
                flops,
            )
            if not flops and not bytes_moved:
                unmodeled.append((suite, benchmark))

        self.assertEqual(
            sorted(unmodeled),
            [
                ("cpu/view_metadata", "broadcast_in_dim_view"),
                ("cpu/view_metadata", "reshape_view"),
                ("cpu/view_metadata", "slice_view"),
                ("cpu/view_metadata", "transpose_view"),
            ],
        )


def lcg_value(index: int, seed: int) -> float:
    x = (index * 6_364_136_223_846_793_005 + seed * 1_442_695_040_888_963_407) % (1 << 64)
    return ((x % 2048) - 1024.0) / 1024.0


class BatchFamilyFixtureTests(unittest.TestCase):
    """cpu/linalg_batch_families: PyTorch and JAX mirror the Rust case list and fixtures."""

    def test_pytorch_and_jax_cases_and_fixtures_agree_with_the_rust_layout(self) -> None:
        import jax
        import numpy as np

        jax.config.update("jax_enable_x64", True)
        jax.config.update("jax_platform_name", "cpu")
        torch_module = load_module(
            "benchmark_cpu_public_api_python",
            ROOT / "scripts" / "benchmark_cpu_public_api_python.py",
        )
        jax_module = load_module(
            "benchmark_cpu_public_api_jax",
            ROOT / "scripts" / "benchmark_cpu_public_api_jax.py",
        )
        torch_cases = [case[:4] for case in torch_module.batch_family_cases()]
        jax_cases = [case[:4] for case in jax_module.batch_family_cases()]
        # Same rows as the Rust runner: 8 f64 families x 19 square shapes, 4 tall rows, c64 svd and
        # eigh (19 each) plus the c64 tall svd.
        self.assertEqual(len(torch_cases), 8 * 19 + 4 + 19 * 2 + 1)
        self.assertEqual(len(set(torch_cases)), len(torch_cases))
        self.assertEqual(torch_cases, jax_cases)

        n, batch = 4, 3
        hpd = torch_module.batch_family_input(True, False, batch, n, n).get()
        for item in range(batch):
            off = item * n * n
            for col in range(n):
                for row in range(n):
                    expected = (0.125 / n) * (
                        lcg_value(off + row + col * n, 1) + lcg_value(off + col + row * n, 1)
                    ) + ((2.0 + col / n) if row == col else 0.0)
                    self.assertEqual(hpd[item, row, col].item(), expected)
        for args in [(True, False, 3, 4, 4), (True, True, 3, 4, 4), (False, True, 8, 8, 8), (False, False, 1, 64, 24)]:
            np.testing.assert_array_equal(
                torch_module.batch_family_input(*args).get().numpy(),
                np.asarray(jax_module.batch_family_input(*args).get()),
            )


if __name__ == "__main__":
    unittest.main()
