"""Suite-definition and dashboard fairness tests for tenferro-benchmark#628.

Covers all three harness fairness fixes:
1. cpu/fft calls-per-sample uniformity across all arms, plus 'not comparable'
   marking in run.yaml and chart exclusion when arms cannot be equalized.
2. gpu/permutation allocation symmetry: pairing pytorch-cuda (copy_) with
   tenferro-cuda-destination-reuse and pytorch-cuda-allocating (contiguous())
   with allocating tenferro arms, with no cross-policy charted ratios.
3. gpu/reuse_contraction *_strided_read rows: excluding JAX (which materializes
   .T into a contiguous buffer) from ratios and charts using #626's layout_class
   check so strided-vs-contiguous pairings cannot be charted.
"""

from __future__ import annotations

import json
import shutil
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

import benchmark_cpu_fft_python as cpu_fft_py
import benchmark_gpu_permutation_python as gpu_perm_py
import finalize_run
import format_cpu_fft_results
import format_gpu_permutation_results
import generate_dashboard as dashboard
import layout_class
import render_run
import validate_benchmark_suite


class CpuFftCallsPerSampleTests(unittest.TestCase):
    """Fix 1: cpu/fft uses one calls-per-sample rule for every arm, or marks 'not comparable'."""

    def test_rust_and_python_share_calls_per_sample_rule_without_mode_exceptions(self) -> None:
        rust_src = (ROOT / "src/bin/benchmark_cpu_fft.rs").read_text(encoding="utf-8")
        self.assertIn("const SHORT_FFT_MAX_LEN: usize = 16_384;", rust_src)
        self.assertIn("const SHORT_FFT_CALLS_PER_SAMPLE: usize = 128;", rust_src)
        self.assertIn("fn calls_per_sample(n: usize) -> usize", rust_src)
        # No arm may bypass the calls-per-sample rule.
        self.assertNotIn("!matches!(mode, TenferroMode::Eager | TenferroMode::Trace)", rust_src)

        for fn_name in ("fn time_case(", "fn time_trace_case(", "fn time_eager_case("):
            body = rust_src.split(fn_name, 1)[1].split("\nfn ", 1)[0]
            self.assertIn("calls_per_sample(n)", body, fn_name)
            self.assertIn("/ count as f64", body, fn_name)

        self.assertEqual(cpu_fft_py.calls_per_sample(16), 128)
        self.assertEqual(cpu_fft_py.calls_per_sample(16_384), 128)
        self.assertEqual(cpu_fft_py.calls_per_sample(16_385), 1)
        self.assertEqual(cpu_fft_py.calls_per_sample(1_048_576), 1)

    def test_unequal_calls_per_sample_marks_not_comparable_in_run_yaml_and_excludes_charts(self) -> None:
        fixture = ROOT / "tests/fixtures/render_run/fft/20261018_050000"
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "20261018_050000"
            shutil.copytree(fixture, run_dir)
            csv_path = run_dir / "cpu_fft_t1_20261018_050000.csv"
            csv_path.write_text(
                "suite,benchmark,dtype,threads,shape,backend,median_ms,iqr_ms,status,notes\n"
                'cpu/fft,fft,c64,1,1d_n1024,tenferro-fft-executor-cached,0.012,0.001,ok,"cached; operations_per_sample=128; median_batch_ms=1.536"\n'
                'cpu/fft,fft,c64,1,1d_n1024,tenferro-fft-eager,0.025,0.002,ok,"eager; operations_per_sample=1; median_batch_ms=0.025"\n'
                'cpu/fft,fft,c64,1,1d_n1024,pytorch-cpu,0.014,0.001,ok,"torch; operations_per_sample=128; median_batch_ms=1.792"\n',
                encoding="utf-8",
            )

            finalize_run.finalize(run_dir)
            run_yaml = run_dir / "run.yaml"
            self.assertTrue(validate_benchmark_suite.validate_run(run_yaml))
            meta = yaml.safe_load(run_yaml.read_text(encoding="utf-8"))
            nc = meta["collection"]["not_comparable_rows"]
            row_id = "cpu/fft|fft|c64|1|1d_n1024"
            self.assertIn(row_id, nc)
            self.assertEqual(nc[row_id]["status"], "not comparable")
            self.assertEqual(
                nc[row_id]["operations_per_sample"],
                {
                    "pytorch-cpu": 128,
                    "tenferro-fft-eager": 1,
                    "tenferro-fft-executor-cached": 128,
                },
            )

            out_dir = Path(tmp) / "out"
            render_run.render_fft(run_dir, out_dir)
            report = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("### Comparability", report)
            self.assertIn("`1d_n1024` (not comparable)", report)
            # Original medians are preserved without fabricating per-call numbers.
            self.assertIn("0.025 ± 0.002", report)

            summary = json.loads((out_dir / "fft.summary.json").read_text(encoding="utf-8"))
            self.assertTrue(all(r.get("comparability") == "not comparable" for r in summary["rows"]))
            self.assertEqual(dashboard.suite_ratios(summary, "cpu/fft"), {})
            case = dashboard.CaseView(
                case="fft",
                group="suite=cpu/fft / dtype=c64 / threads=1 / shape=1d_n1024",
                regime=dashboard.THROUGHPUT,
                runs=7,
                rows=summary["rows"],
            )
            grouped = dashboard.case_rows(summary)
            ratio_item = dashboard.case_ratio_row(case, "cpu/fft", {}, grouped)
            self.assertEqual(ratio_item["contenders"], [])
            self.assertEqual(ratio_item["measured"], [])
            self.assertEqual(dashboard.svg_ratio_chart([ratio_item], "PyTorch"), "")
            chart_html = dashboard.svg_case_chart(summary["rows"], "ms", suite_id="cpu/fft")
            self.assertIn("not comparable", chart_html)
            self.assertNotIn("<svg", chart_html)


class GpuPermutationAllocationFairnessTests(unittest.TestCase):
    """Fix 2: gpu/permutation pairs destination-reuse with destination-reuse and allocating with allocating."""

    def test_suite_manifest_runner_and_docs_declare_pytorch_allocating_and_reuse_pairing(self) -> None:
        suite = yaml.safe_load((ROOT / "benchmarks/gpu/permutation.yaml").read_text(encoding="utf-8"))
        self.assertIn("pytorch-cuda-allocating", suite["backends"])
        self.assertIn("pytorch-cuda-allocating", gpu_perm_py.ALL_BACKENDS)
        self.assertIn("pytorch-cuda-allocating", gpu_perm_py._RUNNERS)

        patterns = json.loads((ROOT / "data/instances/gpu_permutation_patterns.json").read_text(encoding="utf-8"))["patterns"]
        for pattern in patterns:
            participants = set(pattern["participants_gpu"])
            if participants == {"memcpy-d2d"}:
                self.assertNotIn("pytorch-cuda-allocating", participants)
            else:
                self.assertIn("pytorch-cuda-allocating", participants, pattern["id"])

        runner = (ROOT / "scripts/run_gpu_permutation.sh").read_text(encoding="utf-8")
        self.assertIn("for backend in pytorch-cuda pytorch-cuda-allocating memcpy-d2d; do", runner)

        docs = (ROOT / "docs/gpu-permutation-suite.md").read_text(encoding="utf-8")
        self.assertIn("pytorch-cuda-allocating", docs)
        self.assertIn("pair `tenferro-cuda-destination-reuse`", docs)
        self.assertNotIn("Use `tenferro-cuda-to-contiguous` as the primary tenferro-rs column", docs)

    def test_pytorch_allocating_layout_forces_real_allocation_even_on_2d_transpose(self) -> None:
        import torch

        # On a 2D col-major [8, 4] tensor transposed by [1, 0], src_permuted is
        # already C-contiguous; reversing axes before .contiguous() guarantees a
        # fresh col-major allocation rather than a metadata no-op.
        shape = [8, 4]
        perm = [1, 0]
        out_shape = [shape[p] for p in perm]
        data = gpu_perm_py.deterministic_data(8 * 4)
        flat = torch.from_numpy(data.copy())
        src_view = torch.as_strided(flat, size=shape, stride=gpu_perm_py.col_major_strides(shape))
        src_permuted = src_view.permute(*perm)
        self.assertTrue(src_permuted.is_contiguous())

        reversed_axes = list(range(len(shape)))[::-1]
        src_col_target = src_permuted.permute(*reversed_axes)
        self.assertFalse(src_col_target.is_contiguous())
        out = src_col_target.contiguous()
        self.assertNotEqual(out.data_ptr(), flat.data_ptr())
        out_view = out.permute(*reversed_axes)
        self.assertEqual(list(out_view.shape), out_shape)
        self.assertEqual(list(out_view.stride()), gpu_perm_py.col_major_strides(out_shape))
        ref = gpu_perm_py.compute_reference(
            {"shape": shape, "perm": perm, "src_layout": {"kind": "col_major"}},
            data,
        )
        np.testing.assert_array_equal(out_view.numpy(), ref)

    def test_formatter_groups_pytorch_allocating_with_allocating_tenferro_arms(self) -> None:
        records = [
            {
                "pattern_id": "transpose_2d_32768_16384",
                "label": "2D transpose",
                "dtype": "f64",
                "status": "ok",
                "median_ms": ms,
                "backend": backend,
                "per_call_allocation": alloc,
            }
            for backend, ms, alloc in (
                ("tenferro-cuda-transpose", 5.4, True),
                ("tenferro-cuda-to-contiguous", 5.3, True),
                ("pytorch-cuda-allocating", 22.0, True),
                ("tenferro-cuda-destination-reuse", 5.2, False),
                ("cutensor", 5.1, False),
                ("pytorch-cuda", 20.8, False),
            )
        ]
        table = "\n".join(format_gpu_permutation_results.format_table(records))
        allocating, reusing = table.split("## Reusing output")
        self.assertIn("PyTorch CUDA allocating (ms)", allocating)
        self.assertIn("tenferro-rs CUDA to_contiguous (ms)", allocating)
        self.assertNotIn("tenferro-rs CUDA copy_read_into (ms)", allocating)
        self.assertIn("tenferro-rs CUDA copy_read_into (ms)", reusing)
        self.assertIn("PyTorch CUDA (ms)", reusing)
        self.assertNotIn("PyTorch CUDA allocating (ms)", reusing)

    def test_dashboard_never_pairs_allocating_with_reusing_arms(self) -> None:
        # On the committed summary (now including pytorch-cuda-allocating),
        # destination-reusing arms pair only with reusing baselines and
        # allocating arms pair only with pytorch-cuda-allocating.
        doc = json.loads((ROOT / "result/nvidia-gpu/gpu/permutation.summary.json").read_text(encoding="utf-8"))
        ratios = dashboard.suite_ratios(doc, "gpu/permutation")
        self.assertEqual(set(ratios["vs PyTorch"]["arms"]), {"copy_into"})
        self.assertEqual(set(ratios["vs cuTENSOR"]["arms"]), {"copy_into"})
        self.assertEqual(set(ratios["vs PyTorch (allocating)"]["arms"]), {"transpose", "to_contiguous"})

        # Even when pytorch-cuda-allocating is absent (pre-refresh summary),
        # allocating tenferro arms must NEVER be divided by reusing pytorch-cuda or cutensor.
        doc_without_alloc = {
            **doc,
            "rows": [r for r in doc["rows"] if r["backend"] != "pytorch-cuda-allocating"],
        }
        ratios_without_alloc = dashboard.suite_ratios(doc_without_alloc, "gpu/permutation")
        self.assertEqual(set(ratios_without_alloc["vs PyTorch"]["arms"]), {"copy_into"})
        self.assertEqual(set(ratios_without_alloc["vs cuTENSOR"]["arms"]), {"copy_into"})
        self.assertNotIn("vs PyTorch (allocating)", ratios_without_alloc)

        # In case_ratio_row (landing chart) and svg_case_chart (suite page),
        # allocating arms get no ratio against reusing pytorch-cuda when
        # pytorch-cuda-allocating is absent.
        grouped = dashboard.grouped_workloads(doc_without_alloc)
        by_case = dashboard.case_rows(doc_without_alloc)
        for (case_id, group), rows in grouped.items():
            if case_id == "memcpy_24d_64x2":
                continue
            cv = dashboard.CaseView(case=case_id, group=group, regime=dashboard.THROUGHPUT, runs=15, rows=rows)
            item = dashboard.case_ratio_row(cv, "gpu/permutation", {}, by_case)
            labels = {c["label"] for c in item["contenders"]}
            self.assertNotIn("transpose", labels, case_id)
            self.assertNotIn("to_contiguous", labels, case_id)
            if case_id == "tn_light_415_24d_scattered_to_colmajor_gpu":
                self.assertNotIn("copy_into", labels)
            else:
                self.assertIn("copy_into", labels, case_id)

            _, baseline = dashboard.case_baseline(cv, "gpu/permutation", {}, by_case)
            svg = dashboard.svg_case_chart(rows, "ms", 15, baseline, "PyTorch", suite_id="gpu/permutation")
            # Every tenferro-cuda-to-contiguous / transpose bar must NOT carry a ratio suffix against reusing PyTorch.
            for backend in ("tenferro-cuda-transpose", "tenferro-cuda-to-contiguous"):
                if any(r["backend"] == backend for r in rows):
                    idx = svg.find(f">{backend}<")
                    self.assertNotEqual(idx, -1)
                    snippet = svg[idx:idx + 400]
                    self.assertNotIn("x</text>", snippet, f"{case_id} {backend}: {snippet}")


class StridedReadJaxExclusionTests(unittest.TestCase):
    """Fix 3: gpu/reuse_contraction *_strided_read excludes JAX ratios using #626's layout_class check."""

    def test_layout_class_rejects_strided_vs_contiguous_and_jax_materialized_strided_read(self) -> None:
        contig = {"case": "reduce_sum_contiguous_axis_f64_n1048576", "backend": "tenferro-cuda-eager", "layout_class": "contiguous_axis"}
        strided = {"case": "reduce_sum_strided_axis_f64_n1048576", "backend": "pytorch-cuda", "layout_class": "strided_axis"}
        self.assertFalse(layout_class.backends_layout_compatible(contig, strided, suite_id="gpu/isolated_ops"))

        tf_read = {"case": "reduce_sum_strided_read_strided_axis_f64_n1048576", "group": "reduce_sum_strided_read", "backend": "tenferro-cuda-eager", "layout_class": "strided_axis"}
        pt_read = {"case": "reduce_sum_strided_read_strided_axis_f64_n1048576", "group": "reduce_sum_strided_read", "backend": "pytorch-cuda", "layout_class": "strided_axis"}
        jax_read = {"case": "reduce_sum_strided_read_strided_axis_f64_n1048576", "group": "reduce_sum_strided_read", "backend": "jax-cuda", "layout_class": "strided_axis"}
        self.assertTrue(layout_class.backends_layout_compatible(tf_read, pt_read, suite_id="gpu/reuse_contraction"))
        self.assertFalse(layout_class.backends_layout_compatible(tf_read, jax_read, suite_id="gpu/reuse_contraction"))

        # Elementwise and einsum_plan *_strided_read cases also materialize .T in JAX.
        for case_id in ("add_strided_read_f64_n1048576", "einsum_plan_strided_read_f64_s256"):
            tf_row = {"case": case_id, "backend": "tenferro-cuda-eager"}
            jax_row = {"case": case_id, "backend": "jax-cuda"}
            pt_row = {"case": case_id, "backend": "pytorch-cuda"}
            self.assertTrue(layout_class.backends_layout_compatible(tf_row, pt_row, suite_id="gpu/reuse_contraction"))
            self.assertFalse(layout_class.backends_layout_compatible(tf_row, jax_row, suite_id="gpu/reuse_contraction"))

    def test_dashboard_excludes_jax_ratios_and_charts_on_committed_reuse_contraction_strided_read_rows(self) -> None:
        doc = json.loads((ROOT / "result/nvidia-gpu/gpu/reuse_contraction.summary.json").read_text(encoding="utf-8"))
        grouped = dashboard.grouped_workloads(doc)
        by_case = dashboard.case_rows(doc)
        rules = {rule.column: rule for rule in dashboard.ratio_rules_for("gpu/reuse_contraction")}

        strided_checked = 0
        for (case_id, group), rows in grouped.items():
            jax_entries = dashboard.case_ratio_entries(
                rows, case_id, rules["vs JAX"], {}, by_case, suite_id="gpu/reuse_contraction"
            )
            cv = dashboard.CaseView(case=case_id, group=group, regime=dashboard.THROUGHPUT, runs=15, rows=rows)
            ratio_item = dashboard.case_ratio_row(cv, "gpu/reuse_contraction", {}, by_case)
            contender_labels = {c["label"] for c in ratio_item["contenders"]}
            flags = dashboard.compute_case_flags(rows, suite_id="gpu/reuse_contraction")

            if layout_class.is_strided_read_case(case_id, group=group):
                strided_checked += 1
                self.assertEqual(jax_entries, {}, f"JAX ratio leaked on {case_id}")
                self.assertNotIn("JAX", contender_labels, f"JAX bar leaked on {case_id}")
                self.assertNotIn("eager/jax", flags, f"eager/jax flag leaked on {case_id}")
                _, baseline = dashboard.case_baseline(cv, "gpu/reuse_contraction", {}, by_case)
                self.assertNotEqual((baseline or {}).get("backend"), "jax-cuda", case_id)
                svg = dashboard.svg_case_chart(rows, "ms", 15, baseline, "PyTorch", suite_id="gpu/reuse_contraction")
                if any(r["backend"] == "jax-cuda" and r["status"] == "ok" for r in rows):
                    self.assertIn("JAX ratio excluded", svg, f"missing JAX exclusion note on {case_id}")
                ratio_svg = dashboard.svg_ratio_chart([ratio_item], "PyTorch")
                if "<svg" in ratio_svg:
                    self.assertNotIn("JAX ", ratio_svg, f"JAX ratio bar plotted for {case_id}")

        self.assertGreater(strided_checked, 20)

        # Non-strided_read rows with matching batching still compute JAX ratios normally.
        normal_rows = [
            {"case": "tensordot_f64_n262144", "group": "tensordot", "backend": "tenferro-cuda-eager", "median": 0.02, "status": "ok", "verified": True, "operations_per_sample": 32},
            {"case": "tensordot_f64_n262144", "group": "tensordot", "backend": "jax-cuda", "median": 0.04, "status": "ok", "verified": True, "operations_per_sample": 32},
            {"case": "tensordot_f64_n262144", "group": "tensordot", "backend": "pytorch-cuda", "median": 0.02, "status": "ok", "verified": True, "operations_per_sample": 32},
        ]
        normal_entries = dashboard.case_ratio_entries(
            normal_rows, "tensordot_f64_n262144", rules["vs JAX"], {}, {}, suite_id="gpu/reuse_contraction"
        )
        self.assertAlmostEqual(normal_entries["eager"], 0.5)

    def test_mismatched_layout_class_rows_never_chart_ratio(self) -> None:
        rows = [
            {"case": "reduce_sum_strided_axis_f64_n1048576", "backend": "tenferro-cuda-eager", "median": 2.0, "status": "ok", "verified": True, "layout_class": "strided_axis"},
            {"case": "reduce_sum_strided_axis_f64_n1048576", "backend": "pytorch-cuda", "median": 1.0, "status": "ok", "verified": True, "layout_class": "contiguous_axis"},
        ]
        doc = {"suite_id": "gpu/isolated_ops", "rows": rows}
        self.assertEqual(dashboard.suite_ratios(doc, "gpu/isolated_ops"), {})
        cv = dashboard.CaseView(case="reduce_sum_strided_axis_f64_n1048576", group="", regime=dashboard.THROUGHPUT, runs=15, rows=rows)
        item = dashboard.case_ratio_row(cv, "gpu/isolated_ops", {}, dashboard.case_rows(doc))
        self.assertEqual(item["contenders"], [])


if __name__ == "__main__":
    unittest.main()
