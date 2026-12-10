#!/usr/bin/env python3
"""Check actual setup/synchronization/output lifetime and comparison semantics."""

import ast
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_cpu_ops_python as ops
import format_gpu_permutation_results as permutation
import format_cpu_ops_results as cpu_formatter
import tensornetwork_contract as tnc


class TimingBoundaries(unittest.TestCase):
    def test_eager_einsum_enters_shared_scope_before_sampling(self):
        source = (ROOT / "src/main.rs").read_text()
        self.assertIn("fn run_instance_eager_in_scope(", source)
        wrapper = source.split("fn run_instance_eager(", 1)[1].split(
            "fn run_instance_eager_in_scope(", 1
        )[0]
        measured = source.split("fn run_instance_eager_in_scope(", 1)[1].split(
            "fn run_instance(", 1
        )[0]
        self.assertIn("let mut engine = cpu_engine()?", wrapper)
        self.assertIn("run_instance_eager_in_scope(&mut engine,", wrapper)
        self.assertNotIn("Instant::now()", wrapper)
        entered = measured.split("ctx.with_eager_session(engine,", 1)
        self.assertEqual(len(entered), 2)
        self.assertIn("let prepared = prepare_eager_path", entered[0])
        sample = entered[1].split("let mut durations", 1)[1].split("let (median, iqr)", 1)[0]
        self.assertLess(sample.index("source_operands.to_vec()"), sample.index("let t0 = Instant::now()"))
        self.assertIn("contract_once_eager(", sample)
        self.assertNotIn("with_eager_session(", sample)

    def test_setup_and_destruction_outside_clock_even_with_zero_warmups(self):
        state = {
            "timed": False,
            "clock": 0,
            "setup": 0,
            "execute": 0,
            "drop": 0,
            "sync": 0,
        }

        class Output:
            def __del__(self):
                self_check.assertFalse(state["timed"])
                state["drop"] += 1

        self_check = self

        def setup():
            self.assertFalse(state["timed"])
            state["setup"] += 1
            return (state["setup"],)

        def execute(inputs):
            self.assertTrue(state["timed"])
            state["execute"] += 1
            return Output()

        def sync(value):
            for item in value:
                if isinstance(item, Output):
                    self.assertTrue(state["timed"])
                    state["sync"] += 1

        def clock():
            state["timed"] = not state["timed"]
            state["clock"] += 1
            return state["clock"] * 1_000_000

        with patch.object(ops.time, "perf_counter_ns", clock):
            median, _ = ops.bench(
                ops.PreparedCase(setup, execute), sync, runs=2, warmups=0
            )
        self.assertAlmostEqual(median, 1.0)
        self.assertEqual(
            [state[k] for k in ("setup", "execute", "drop", "sync")], [3, 3, 3, 3]
        )

    def test_cpu_ops_calibration_retains_outputs_and_obeys_memory_cap(self):
        state = dict(timed=False, live=0, clock=0, setup=0, calls=0)
        test = self

        class Value:
            def __init__(self):
                test.assertTrue(state["timed"])
                state["live"] += 1
            def __del__(self):
                test.assertFalse(state["timed"])
                state["live"] -= 1

        def setup():
            self.assertFalse(state["timed"])
            state["setup"] += 1
            return ()

        def execute(_):
            self.assertGreater(state["setup"], state["calls"])
            state["calls"] += 1
            return Value()

        def clock():
            if state["timed"]:
                self.assertGreater(state["live"], 0)
            else:
                self.assertEqual(state["live"], 0)
            state["timed"] = not state["timed"]
            state["clock"] += 1
            return state["clock"] * 1_000_000

        raw = {}
        with patch.object(ops.time, "perf_counter_ns", clock), patch.object(
            ops, "RETENTION_BUDGET_BYTES", ops.retention_estimate("2x2xbatch16") * 4
        ):
            median, _ = ops.bench(ops.PreparedCase(setup, execute), lambda _: None,
                                  runs=2, warmups=0, shape="2x2xbatch16", raw=raw)
        self.assertEqual(raw["operations_per_sample"], 4)
        self.assertEqual(raw["batch_elapsed_ns"], [1_000_000, 1_000_000])
        self.assertEqual(raw["per_operation_ns"], [250_000, 250_000])
        self.assertEqual(median, 0.25)
        self.assertEqual(state["live"], 0)
        self.assertEqual(state["setup"], state["calls"])

    def test_short_batches_keep_all_outputs_until_one_timer_stops(self):
        import benchmark_cpu_fft_python as fft
        import benchmark_cpu_public_api_python as public
        for module in (fft, public):
            with self.subTest(module=module.__name__):
                state = dict(timed=False, live=0, calls=0, clock=0)
                class Output:
                    def __init__(self):
                        self.measured = state['timed']
                        if self.measured:
                            state['live'] += 1
                            state['calls'] += 1
                    def __del__(self):
                        if self.measured:
                            # A final output must survive through timer stop.
                            if state['timed']:
                                state['premature_drop'] = True
                            state['live'] -= 1
                def clock():
                    if state['timed']:
                        self.assertEqual(state['live'], 4)
                    else:
                        self.assertEqual(state['live'], 0)
                    state['timed'] = not state['timed']
                    state['clock'] += 1
                    return state['clock'] * 0.004
                with patch.object(module.time, 'perf_counter', clock):
                    median, _ = module.bench(Output, 2, 0, 4)
                self.assertAlmostEqual(median, 1.0)
                self.assertEqual(state['calls'], 8)
                self.assertEqual(state['clock'], 4)
                self.assertEqual(state['live'], 0)
                self.assertNotIn('premature_drop', state)

    def test_all_cpu_ops_fixture_callbacks_are_prepared(self):
        tree = ast.parse((ROOT / "scripts/benchmark_cpu_ops_python.py").read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "emit_row"
            ):
                for arg in node.args:
                    if isinstance(arg, ast.Lambda):
                        self.fail(f"unprepared timed lambda at line {arg.lineno}")
                    if (
                        isinstance(arg, ast.Call)
                        and isinstance(arg.func, ast.Name)
                        and arg.func.id == "PreparedCase"
                    ):
                        operation = ast.unparse(arg.args[1])
                        for fixture in (
                            "data(",
                            "spd(",
                            "well_conditioned(",
                            "tensor(",
                            "array(",
                            "jax.grad(",
                        ):
                            self.assertNotIn(fixture, operation)

    def test_cpu_report_does_not_relabel_historical_small_timings(self):
        import csv
        import tempfile

        for policy in ("", "bounded_batch_shared_cpu"):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "cpu_ops.csv"
                row = dict(suite="small", benchmark="matmul", dtype="f64", threads="1",
                           shape="2x2", backend="tenferro-eager", median_ms="0.001",
                           iqr_ms="0.0001", status="ok", sampling_policy=policy)
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
                report = cpu_formatter.format_table([path])
                self.assertEqual("isolated-call diagnostics" in report, not bool(policy))
                self.assertEqual("normalized per operation" in report, bool(policy))

    def test_cpu_report_eager_backward_text_follows_the_recorded_rows(self):
        # #471: runs recorded before the harness measured eager backward keep
        # the sentence that explains their `unsupported` rows; measured runs
        # describe how the reverse pass is timed; a page mixing both says so.
        import csv
        import tempfile

        legacy = cpu_formatter.LEGACY_EAGER_BACKWARD_STATUS + "; setup-inclusive timings disabled"
        measured_text = cpu_formatter.EAGER_SESSION_POLICY_TEXT
        legacy_text = cpu_formatter.LEGACY_EAGER_BACKWARD_TEXT
        mixed_note = "come from runs recorded before the harness measured them"
        cases = {
            "legacy": ([legacy], legacy_text, [measured_text, mixed_note]),
            "measured": (["ok"], measured_text, [legacy_text, mixed_note]),
            "mixed": ([legacy, "ok"], measured_text + " Eager backward rows shown as unsupported " + mixed_note, [legacy_text]),
        }
        for name, (statuses, sentence, absent) in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                paths = []
                for threads, status in enumerate(statuses, start=1):
                    path = Path(directory) / f"cpu_ops_t{threads}.csv"
                    measured = status == "ok"
                    row = dict(suite="small", benchmark="grad_sum_matmul_backward", dtype="f64",
                               threads=str(threads), shape="2x2", backend="tenferro-eager",
                               median_ms="0.09" if measured else "",
                               iqr_ms="0.001" if measured else "",
                               status=status, sampling_policy="bounded_batch_shared_cpu")
                    with path.open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                        writer.writerow(row)
                    paths.append(path)
                report = cpu_formatter.format_table(paths)
                self.assertIn(sentence, report)
                for text in absent:
                    self.assertNotIn(text, report)
                self.assertEqual("0.090" in report, "ok" in statuses)

    def test_cpu_report_normalizes_historical_backend_labels(self):
        # Pre-#2004 raw runs under data/results/** spell the tenferro CPU rows
        # cpu-faer/system-*, so re-formatting them must still map them onto the
        # eager column alongside the current names.
        for backend in ("native", "blas-openblas", "blas-accelerate", "blas-mkl",
                        "cpu-faer", "system-openblas", "system-accelerate", "system-mkl"):
            with self.subTest(backend=backend):
                self.assertEqual("tenferro-eager",
                                 cpu_formatter.normalize_backend({"backend": backend}))
        self.assertEqual("pytorch-cpu", cpu_formatter.normalize_backend({"backend": "pytorch-cpu"}))

    def test_direct_and_eager_are_distinct_even_with_legacy_override(self):
        self.assertIn("tenferro-direct", cpu_formatter.BACKEND_ORDER)
        self.assertNotEqual(
            cpu_formatter.BACKEND_LABELS["tenferro-direct"],
            cpu_formatter.BACKEND_LABELS["tenferro-eager"],
        )

    def test_output_reuse_has_separate_fastest_comparison(self):
        records = [
            dict(
                pattern_id="p",
                label="test",
                dtype="f64",
                status="ok",
                median_ms=ms,
                backend=backend,
                allocates_output=allocate,
            )
            for backend, ms, allocate in [
                ("tenferro-cuda-transpose", 3.0, True),
                ("tenferro-cuda-destination-reuse", 2.0, False),
                ("pytorch-cuda", 1.0, False),
            ]
        ]
        report = "\n".join(permutation.format_table(records))
        allocating, reuse = report.split("## Reusing output")
        self.assertIn("**3.000**", allocating)
        self.assertNotIn("PyTorch", allocating)
        self.assertIn("**1.000**", reuse)
        self.assertNotIn("transpose (ms)", reuse)

    def test_prepared_tensor_network_matches_tree_execution(self):
        import numpy as np

        inputs = [np.arange(6.0).reshape(2, 3), np.arange(12.0).reshape(3, 4)]
        tree = {
            "isleaf": False,
            "args": [
                {"isleaf": True, "tensorindex": 1},
                {"isleaf": True, "tensorindex": 2},
            ],
            "eins": {"ixs": [[1, 2], [2, 3]], "iy": [1, 3]},
        }
        run = tnc.prepare_tree(tree, inputs, "numpy")
        np.testing.assert_array_equal(run(inputs), inputs[0] @ inputs[1])
        np.testing.assert_array_equal(
            run([inputs[0] + 1, inputs[1]]), (inputs[0] + 1) @ inputs[1]
        )


if __name__ == "__main__":
    unittest.main()
