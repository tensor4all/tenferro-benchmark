"""Numerical and setup-contract checks for the six candidate operations."""
import csv
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import public_api_candidates as candidates
import benchmark_cpu_public_api_python as pytorch_runner
import benchmark_cpu_public_api_jax as jax_runner
import format_cpu_ops_results as cpu_formatter


class CandidateTests(unittest.TestCase):
    def setUp(self):
        import jax
        jax.config.update("jax_enable_x64", True)

    def test_compact_qr_reconstruction_and_solve_output_reuse(self):
        import numpy as np
        for factory in (candidates.pytorch_linalg_cases, candidates.jax_linalg_cases):
            rows = factory(shapes=((12, 8),), solve_sizes=(8,))
            self.assertEqual(len(rows), 4)
            for row in rows:
                op = row[-1]
                if op is None:
                    continue
                with self.assertRaisesRegex(RuntimeError, "prepared"):
                    op()
                op.prepare()
                op.validate()
                op.validate()  # repeated solve must overwrite the same storage
        a = candidates.qr_fixture(12, 8, deficient=True)
        self.assertEqual(np.linalg.matrix_rank(a), 6)
        np.testing.assert_array_equal(a[:, 6:], 0)
        # Independent Rust LCG formula, logical column-major index.
        for i, j in ((0, 0), (3, 1), (8, 4)):
            idx = i + 12*j
            value = (((idx*6364136223846793005+1442695040888963407) % (1<<64)) % 2048-1024)/1024
            expected = value*(0.125/12)+(2+j/8 if i == j else 0)
            self.assertEqual(a[i, j], expected)

    def test_selection_broadcast_and_masked_log_softmax(self):
        import numpy as np
        import torch
        import jax.numpy as jnp
        for framework, lazy, array in (("pytorch", pytorch_runner.LazyTensor, torch.tensor),
                                      ("jax", jax_runner.LazyArray, jnp.asarray)):
            condition = lazy(lambda: array([[True], [False]]))
            x = lazy(lambda: array([[1.0, 2.0, 3.0]]))
            y = lazy(lambda: array([[-1.0, -2.0, -3.0]]))
            op = candidates.selection_operation(framework, condition, x, y)
            op.prepare()
            np.testing.assert_array_equal(np.asarray(op()), [[1, 2, 3], [-1, -2, -3]])
        x = jax_runner.LazyArray(lambda: jnp.array([[1., 2., 3.], [-4., 7., 8.]]))
        mask = jax_runner.LazyArray(lambda: jnp.array([[True, False, True], [False, True, True]]))
        op = candidates.masked_log_softmax_operation(x, mask)
        op.prepare()
        out = np.asarray(op())
        np.testing.assert_array_equal(np.isneginf(out), ~np.asarray(mask.get()))
        np.testing.assert_allclose(np.exp(out).sum(axis=1), 1, rtol=1e-12)

    def test_unsupported_contracts_are_rows_without_timing(self):
        args = SimpleNamespace(num_threads=1, runs=1, warmups=0)
        for runner, rows in ((pytorch_runner, candidates.pytorch_linalg_cases()),
                             (jax_runner, candidates.jax_linalg_cases())):
            stream = io.StringIO()
            writer = csv.DictWriter(stream, fieldnames=runner.FIELDNAMES)
            writer.writeheader()
            with patch.object(runner, "bench", side_effect=AssertionError("must not time unsupported arm")):
                for row in rows:
                    if row[-1] is not None:
                        continue
                    if runner is pytorch_runner:
                        runner.emit_case(writer, args, *row)
                    else:
                        runner.emit_case(writer, args, row)
            emitted = list(csv.DictReader(io.StringIO(stream.getvalue())))
            self.assertTrue(emitted)
            self.assertTrue(all(row["status"] == "unsupported" and not row["median_ms"] for row in emitted))

    def test_cpu_trace_launches_render_next_to_medians_only_when_present(self):
        header = "suite,benchmark,dtype,threads,shape,backend,median_ms,iqr_ms,status,notes\n"
        base_rows = (
            'cpu/neural_public_api,gelu,f32,4,"1024x64",tenferro-direct,0.011000,0.000500,ok,"operations_per_sample=64"\n'
            'cpu/neural_public_api,gelu,f32,4,"1024x64",tenferro-trace,0.040000,0.001000,ok,"operations_per_sample=64"\n'
        )
        with_launches = (
            'cpu/neural_public_api,gelu,f32,4,"1024x64",tenferro-direct,0.011000,0.000500,ok,"operations_per_sample=64"\n'
            'cpu/neural_public_api,gelu,f32,4,"1024x64",tenferro-trace,0.040000,0.001000,ok,"operations_per_sample=64; launches_per_op=8; execution_command_count=5; execution_submissions_per_op=5; elementwise_regions=1/4; region_fused_per_op=0; region_fallback_per_op=1"\n'
            'cpu/neural_public_api,silu,f32,4,"1024x64",tenferro-trace,,,failed,"trace runtime error"\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p_base = Path(tmp) / "base.csv"
            p_base.write_text(header + base_rows)
            md_base = cpu_formatter.format_table([p_base])
            self.assertNotIn("tenferro-rs trace launches/op", md_base)
            self.assertNotIn("## Trace launch counts", md_base)

            self.assertNotIn("## Failed cells", md_base)

            p_launches = Path(tmp) / "launches.csv"
            p_launches.write_text(header + with_launches)
            md_launches = cpu_formatter.format_table([p_launches])
            self.assertIn("tenferro-rs trace mode (ms) | tenferro-rs trace launches/op |", md_launches)
            self.assertIn("| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.011 ± 0.001 | - | 0.040 ± 0.001 | 8 |", md_launches)
            self.assertIn("| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | - | - | failed | - |", md_launches)
            self.assertIn("## Trace launch counts", md_launches)
            self.assertIn("| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 8 | 5 | 5 | 1 (4) | 0 | 1 |", md_launches)
            self.assertIn("## Failed cells", md_launches)
            self.assertIn("| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | failed | trace runtime error |", md_launches)
            summary = cpu_formatter.build_summary([p_launches])
            failed_rows = [r for r in summary["rows"] if r["case"] == "silu" and r["backend"] == "tenferro-trace"]
            self.assertEqual(len(failed_rows), 1)
            self.assertEqual(failed_rows[0]["status"], "failed")
            self.assertEqual(failed_rows[0]["reason"], "trace runtime error")
            self.assertNotIn("launches_per_op", failed_rows[0])
            trace_rows = [r for r in summary["rows"] if r["case"] == "gelu" and r["backend"] == "tenferro-trace"]
            self.assertEqual(len(trace_rows), 1)
            self.assertEqual(trace_rows[0]["launches_per_op"], 8)

    def test_cpu_launches_per_op_column_flows_to_table_and_summary_schema(self):
        import json
        import jsonschema

        self.assertEqual(
            pytorch_runner.FIELDNAMES,
            ["suite", "benchmark", "dtype", "threads", "shape", "backend",
             "median_ms", "iqr_ms", "launches_per_op", "status", "notes"],
        )
        self.assertEqual(jax_runner.FIELDNAMES, pytorch_runner.FIELDNAMES)

        header = "suite,benchmark,dtype,threads,shape,backend,median_ms,iqr_ms,launches_per_op,status,notes\n"
        rows = (
            'cpu/neural_public_api,gelu,f32,4,"1024x64",tenferro-direct,0.011000,0.000500,,ok,"operations_per_sample=64"\n'
            'cpu/neural_public_api,gelu,f32,4,"1024x64",tenferro-trace,0.040000,0.001000,1,ok,"operations_per_sample=64; execution_command_count=1; execution_submissions_per_op=1; elementwise_regions=1/4; region_fused_per_op=1; region_fallback_per_op=0"\n'
        )
        schema = json.loads(
            (Path(__file__).resolve().parents[1] / "schemas/report-summary.schema.json").read_text()
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "column_launches.csv"
            p.write_text(header + rows)
            md = cpu_formatter.format_table([p])
            self.assertIn("| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.011 ± 0.001 | - | 0.040 ± 0.001 | 1 |", md)
            summary = cpu_formatter.build_summary([p])
            jsonschema.validate(summary, schema)
            by_backend = {r["backend"]: r for r in summary["rows"]}
            self.assertEqual(by_backend["tenferro-trace"]["launches_per_op"], 1)
            self.assertNotIn("launches_per_op", by_backend["tenferro-direct"])


if __name__ == "__main__":
    unittest.main()
