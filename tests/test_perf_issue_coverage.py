"""The tenferro-rs perf issue numbers recorded on cases that already exist.

AGENTS.md requires a tenferro-rs performance issue to become a suite case when
it is opened. When another suite already measures the workload, the record is a
`perf_issues` array on that case's instance entry; the older `issue` field is
the suite's originating tenferro-benchmark issue and must not be overwritten.
`cpu/perf_issues` records the number in the generator's `issues` instead, which
also reaches `data/instances/perf_issues.json`.
"""

import json
import unittest
from pathlib import Path

from scripts import generate_perf_issue_cases as gen

ROOT = Path(__file__).resolve().parents[1]

EXISTING = {
    "data/instances/gpu_nn.json": {
        "softplus_f32_n1048576": [2530],
        "softplus_f64_n1048576": [2530],
    },
    "data/instances/gpu_isolated_ops.json": {
        "reduce_sum_contiguous_axis_f64_n1048576": [2625],
        "reduce_sum_strided_axis_f64_n1048576": [2625],
        "reduce_prod_contiguous_axis_f64_n1048576": [2625],
        "reduce_prod_strided_axis_f64_n1048576": [2625],
        "reduce_max_contiguous_axis_f64_n1048576": [2625],
        "reduce_max_strided_axis_f64_n1048576": [2625],
        "reduce_min_contiguous_axis_f64_n1048576": [2625],
        "reduce_min_strided_axis_f64_n1048576": [2625],
        "add_f64_n1048576": [2635],
        "compare_f64_n1048576": [2635],
        "where_select_f64_n1048576": [2635],
        "mul_f64_n1048576": [2635],
        "abs_f64_n1048576": [2635],
    },
    "data/instances/gpu_linalg_public_api.json": {
        "norm_f64_512x512": [2625],
    },
    "data/instances/gpu_permutation_patterns.json": {
        "reverse_18d_3": [2528],
        "reverse_23d_128x2": [2528],
    },
}


def entries(path):
    document = json.loads((ROOT / path).read_text())
    if isinstance(document, list):
        return {case["id"]: case for case in document}
    return {case["id"]: case for case in document.get("cases", document.get("patterns"))}


class PerfIssueCoverageTest(unittest.TestCase):
    def test_existing_cases_carry_the_tracked_issue_number(self):
        for path, expected in EXISTING.items():
            with self.subTest(path=path):
                found = entries(path)
                for case_id, issues in expected.items():
                    self.assertIn(case_id, found)
                    self.assertEqual(
                        sorted(found[case_id].get("perf_issues", [])), sorted(issues)
                    )

    def test_thin_complex_records_2524_and_its_four_thread_control(self):
        rows = gen.thin_complex_cases()
        for row in rows:
            self.assertIn("#2524", row["issues"])
        controls = {row["id"]: row for row in rows if row["thread_counts"] == [4]}
        self.assertEqual(
            set(controls),
            {
                "thin_c64_gemm_8x141_141x282_t4",
                "thin_c64_gemm_8x141_141x282_t4_pytorch",
            },
        )
        cases = entries("data/instances/perf_issues.json")
        recorded = {case_id for case_id, case in cases.items() if "#2524" in case["issues"]}
        self.assertEqual(recorded, {row["id"] for row in rows})

    def test_small_batched_matmul_pairs_every_cell_with_a_direct_loop_reference(self):
        rows = gen.small_batched_matmul_cases()
        self.assertEqual(len(rows), 6 * 3 * 2 * 2 * 2)
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(len(by_id), len(rows))
        for row in rows:
            self.assertEqual(row["kind"], "small_batched_matmul")
            self.assertIn("#2745", row["issues"])
            self.assertEqual(row["thread_counts"], [1])
            p = row["params"]
            # The label alone names scalar type, size, batch and update mode.
            self.assertIn(f"_{p['dtype']}_{p['n']}x{p['n']}_b{p['batch']}_{p['mode']}", row["id"])
            if row["arm"] == "direct-loop":
                self.assertEqual(row["backend"], "rust-loop")
                self.assertIn(row["reference_for"], by_id)
                self.assertEqual(by_id[row["reference_for"]]["arm"], "tenferro")
            else:
                self.assertEqual(row["backend"], "tenferro-rs")
                self.assertIsNone(row.get("reference_for"))
            # Calls under 2**16 scalar multiply-adds are per-call-cost bound; larger are not.
            self.assertEqual(row["size_elements"], p["n"] * p["n"] * p["batch"])
            madds = p["n"] ** 3 * p["batch"]
            self.assertEqual(row["regime"], "throughput" if madds >= 1 << 16 else "latency")
        self.assertEqual({row["regime"] for row in rows}, {"latency", "throughput"})
        self.assertEqual({row["params"]["n"] for row in rows}, {1, 2, 3, 4, 5, 8})
        self.assertEqual({row["params"]["batch"] for row in rows}, {256, 4096, 32769})
        self.assertEqual({row["params"]["dtype"] for row in rows}, {"c64", "f64"})
        self.assertEqual({row["params"]["mode"] for row in rows}, {"overwrite", "accumulate"})
        cases = entries("data/instances/perf_issues.json")
        self.assertEqual(
            {case_id for case_id, case in cases.items() if "#2745" in case["issues"]},
            set(by_id),
        )

    def test_transposed_block_pairs_every_shape_with_a_materialising_copy(self):
        rows = gen.transposed_block_cases()
        self.assertEqual(len(rows), 2 * 2 * 2)
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(len(by_id), len(rows))
        for row in rows:
            self.assertEqual(row["kind"], "transposed_block")
            self.assertIn("#2752", row["issues"])
            self.assertEqual(row["thread_counts"], [1])
            self.assertEqual(row["regime"], "throughput")
            self.assertEqual(row["size_elements"],
                             row["params"]["n"] ** 2 * row["params"]["batch"])
            if row["arm"] == "copy":
                self.assertIn(row["reference_for"], by_id)
                self.assertEqual(by_id[row["reference_for"]]["arm"], "view")
            else:
                self.assertIsNone(row.get("reference_for"))
        self.assertEqual(
            {(row["params"]["dtype"], row["params"]["n"]) for row in rows},
            {("c64", 2), ("c64", 4), ("f64", 2), ("f64", 4)},
        )

    def test_ad_prepare_cases_are_diagnostic_and_paired(self):
        rows = (
            gen.ad_prepare_cases()
            + gen.deep_reverse_mode_prepare_cases()
            + gen.small_tn_ad_prepare_cases()
        )
        self.assertEqual(len(rows), 28)
        for row in rows:
            self.assertEqual(row["kind"], "ad_prepare")
            self.assertEqual(row["measurement_scope"], "issue_workflow_diagnostic")
            self.assertEqual(row["regime"], "latency")
            self.assertEqual(row["thread_counts"], [1])
        by_id = {row["id"]: row for row in rows}
        for graph in ("identity_layout_chain", "conj_chain"):
            for length in (64, 256, 1024):
                target = f"{graph}_prepare_c64_len{length}"
                self.assertIn("#2678", by_id[target]["issues"])
                self.assertEqual(by_id[target]["arm"], "vjp")
                self.assertIsNone(by_id[target].get("reference_for"))
                control = by_id[target + "_forward"]
                self.assertEqual(control["arm"], "forward")
                self.assertEqual(control["reference_for"], target)
        for steps in (1, 2, 3, 10):
            target = f"deep_reverse_mode_prepare_f64_steps{steps}"
            self.assertIn("#2643", by_id[target]["issues"])
            self.assertEqual(by_id[target]["arm"], "vjp")
            self.assertEqual(by_id[target]["params"]["batch"], 64)
            self.assertEqual(by_id[target]["params"]["hidden"], 50)
            control = by_id[target + "_forward"]
            self.assertEqual(control["reference_for"], target)
        for sites in (4, 8, 16, 32):
            target = f"small_tn_ad_prepare_c64_sites{sites}"
            vjp = by_id[target]
            self.assertIn("#2678", vjp["issues"])
            self.assertEqual(vjp["arm"], "vjp")
            self.assertEqual(vjp["params"]["graph"], "small_tn")
            self.assertEqual(vjp["params"]["sites"], sites)
            self.assertEqual(vjp["params"]["d"], 2)
            self.assertEqual(vjp["params"]["bond"], 2)
            self.assertIsNone(vjp.get("reference_for"))
            control = by_id[target + "_forward"]
            self.assertEqual(control["arm"], "forward")
            self.assertEqual(control["reference_for"], target)
        cases = entries("data/instances/perf_issues.json")
        for issue, generated in (
            ("#2678", [row["id"] for row in gen.ad_prepare_cases()]
             + [row["id"] for row in gen.small_tn_ad_prepare_cases()]),
            ("#2643", [row["id"] for row in gen.deep_reverse_mode_prepare_cases()]),
        ):
            self.assertEqual(
                {case_id for case_id, case in cases.items() if issue in case["issues"]},
                set(generated),
            )

    def test_matrix_norm_and_rank_gated_reduction_cases(self):
        norm_rows = gen.gpu_matrix_norm_cases(("nvidia-gpu",))
        self.assertEqual(
            {row["id"] for row in norm_rows},
            {
                "matrix_norm_one_f64_n512",
                "matrix_norm_frobenius_f64_n512",
                "matrix_norm_one_f64_n1024",
                "matrix_norm_inf_f64_n1024",
                "matrix_norm_frobenius_f64_n1024",
            },
        )
        for row in norm_rows:
            self.assertEqual(row["kind"], "matrix_norm")
            self.assertEqual(row["regime"], "throughput")
            self.assertIn("#2636", row["issues"])
            n = row["params"]["n"]
            control = f"matrix_norm_frobenius_f64_n{n}"
            if row["params"]["ord"] == "frobenius":
                self.assertNotIn("reference_for", row)
            else:
                self.assertEqual(row["reference_for"], control)
        reduce_rows = gen.gpu_wide_reduction_cases(("nvidia-gpu",))
        self.assertEqual(
            {row["id"]: row["arm"] for row in reduce_rows},
            {
                "reduce_sum_axis0_f64_rank10_wide": "wide",
                "reduce_sum_axis0_f64_rank10_merged-narrow": "merged-narrow",
            },
        )
        for row in reduce_rows:
            self.assertEqual(row["kind"], "wide_reduction")
            self.assertEqual(row["regime"], "throughput")
            self.assertEqual(row["size_elements"], 4**10)
            self.assertIn("#2637", row["issues"])
        self.assertEqual(
            {row["arm"]: row.get("reference_for") for row in reduce_rows},
            {"wide": None, "merged-narrow": "reduce_sum_axis0_f64_rank10_wide"},
        )
        cases = entries("data/instances/gpu_perf_issues.json")
        for issue, generated in (
            ("#2636", [row["id"] for row in norm_rows]),
            ("#2637", [row["id"] for row in reduce_rows]),
        ):
            self.assertEqual(
                {case_id for case_id, case in cases.items() if issue in case["issues"]},
                set(generated),
            )

    def test_eager_leaf_import_cases_record_2771(self):
        rows = gen.eager_leaf_import_cases()
        self.assertEqual(len(rows), 4)
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(len(by_id), len(rows))
        for row in rows:
            self.assertEqual(row["kind"], "eager_leaf_import")
            self.assertEqual(row["issues"], ["#2771"])
            self.assertEqual(row["thread_counts"], [1])
            self.assertEqual(row["params"]["op"], "variable_from")
            if row["arm"] == "payload-build":
                self.assertEqual(row["backend"], "tenferro-rs")
                self.assertEqual(by_id[row["reference_for"]]["arm"], "owned-import")
            else:
                self.assertEqual(row["arm"], "owned-import")
                self.assertNotIn("reference_for", row)
        # 784x128 is the issue's 401 KB per-call case; 1024x1024 is bandwidth-bound.
        self.assertEqual(
            {row["params"]["rows"]: row["regime"] for row in rows if row["arm"] == "owned-import"},
            {784: "latency", 1024: "throughput"},
        )
        cases = entries("data/instances/perf_issues.json")
        # The #2860 eager_leaf_owned family also records #2771, so match on kind.
        self.assertEqual(
            {case_id for case_id, case in cases.items()
             if "#2771" in case["issues"] and case["kind"] == "eager_leaf_import"},
            set(by_id),
        )

    def test_runtime_run_cases_record_2791_and_2834(self):
        rows = gen.runtime_run_cases()
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(len(by_id), len(rows))
        input_list = [row for row in rows if row["kind"] == "runtime_run_input_list"]
        nodes = [row for row in rows if row["kind"] == "runtime_node_allocations"]
        self.assertEqual(len(input_list), 6)
        self.assertEqual(len(nodes), 4)
        for row in input_list:
            self.assertEqual(row["issues"], ["#2791"])
            self.assertEqual(row["regime"], "latency")
            self.assertEqual(row["thread_counts"], [1])
        for row in nodes:
            self.assertEqual(row["issues"], ["#2834"])
            self.assertEqual(row["regime"], "latency")
            self.assertEqual(row["thread_counts"], [1, 8])
            self.assertEqual(row["params"]["n"], 4096)
        # Every timing row is steady state; only the counting passes are diagnostics,
        # and each counter names the timing row it explains.
        for row in rows:
            if "counter" in row["arm"]:
                self.assertEqual(row["measurement_scope"], "counter_diagnostic")
                self.assertEqual(by_id[row["reference_for"]]["measurement_scope"],
                                 "steady_state")
            else:
                self.assertEqual(row["measurement_scope"], "steady_state")
        for inputs in (1, 4):
            target = f"runtime_run_input_list_f64_run_in{inputs}_n8"
            self.assertEqual(by_id[target]["arm"], "run")
            self.assertNotIn("reference_for", by_id[target])
            self.assertEqual(by_id[f"runtime_run_input_list_f64_run_cached_in{inputs}_n8"]
                             ["reference_for"], target)
            self.assertEqual(by_id[f"runtime_run_input_list_f64_counter_in{inputs}_n8"]
                             ["reference_for"], target)
        # One node of the AD fragment loop, and #2831's 200-node sin chain.
        self.assertEqual(by_id["runtime_node_cost_f64_single_node_run_cached"]
                         ["params"]["nodes"], 1)
        self.assertEqual(by_id["runtime_node_cost_f64_single_node_run_cached"]["arm"],
                         "single_node")
        self.assertEqual(by_id["runtime_node_cost_f64_sin_chain_nodes200_run_cached"]
                         ["params"]["nodes"], 200)
        for target, counter in (
            ("runtime_node_cost_f64_single_node_run_cached",
             "runtime_node_cost_f64_single_node_counter"),
            ("runtime_node_cost_f64_sin_chain_nodes200_run_cached",
             "runtime_node_cost_f64_sin_chain_nodes200_counter"),
        ):
            self.assertEqual(by_id[counter]["reference_for"], target)
        cases = entries("data/instances/perf_issues.json")
        for issue, generated in (
            ("#2791", [row["id"] for row in input_list]),
            ("#2834", [row["id"] for row in nodes]),
        ):
            self.assertEqual(
                {case_id for case_id, case in cases.items() if issue in case["issues"]},
                set(generated),
            )

    def test_gemm_l1_f32_c32_cases_record_2764_and_controls(self):
        rows = gen.gemm_l1_f32_c32_cases()
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(len(by_id), 16)
        for required in (
            "gemm_f32_mm256_t1",
            "gemm_c32_mm256_t1",
            "dot_general_l1_f32_mm16_t1",
            "dot_general_l1_c32_mm16_t1",
        ):
            self.assertIn(required, by_id)
            self.assertEqual(by_id[required]["thread_counts"], [1])
            self.assertIn(f"{required}_pytorch", by_id)
            self.assertEqual(by_id[f"{required}_pytorch"]["reference_for"], required)
        for row in rows:
            self.assertEqual(row["kind"], "gemm_l1_plan")
            self.assertEqual(set(row["issues"]), {"#2764", "#2979", "#2964", "#2922"})
            self.assertIn("#589", row["intent"])
            expected_regime = "throughput" if row["params"]["n"] == 256 else "latency"
            self.assertEqual(row["regime"], expected_regime)
            if row["backend"] == "pytorch-cpu":
                self.assertIn(row["reference_for"], by_id)
            else:
                self.assertNotIn("reference_for", row)
        cases = entries("data/instances/perf_issues.json")
        self.assertEqual(
            {case_id for case_id, case in cases.items() if "#2764" in case["issues"]},
            set(by_id),
        )
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        from benchmark_perf_issues import torch_case
        for cid in ("dot_general_l1_f32_mm16_t1_pytorch", "dot_general_l1_c32_mm16_t1_pytorch"):
            op, check, retained, _ = torch_case(by_id[cid])
            self.assertLess(check(), 1e-4)
            out = op()
            self.assertEqual(retained, out.numel() * out.element_size())

    def test_high_rank_permute_and_cutensor_workspace_cases(self):
        perm_rows = gen.gpu_high_rank_permute_cases(("nvidia-gpu",))
        self.assertEqual(
            {row["id"] for row in perm_rows},
            {"permute_reverse_25d_2_f64", "permute_reverse_25d_2_f64_pytorch"},
        )
        for row in perm_rows:
            self.assertEqual(row["kind"], "high_rank_permute")
            self.assertEqual(row["regime"], "throughput")
            self.assertEqual(row["size_elements"], 1 << 25)
            self.assertEqual((row["params"]["rank"], row["params"]["dim"]), (25, 2))
            self.assertEqual(set(row["issues"]), {"#3015", "#3019"})
            self.assertIn("#590", row["intent"])
        ws_rows = gen.gpu_cutensor_workspace_cases(("nvidia-gpu",))
        ws_by_id = {row["id"]: row for row in ws_rows}
        self.assertIn("cutensor_workspace_borrow_f64_n512", ws_by_id)
        self.assertIn("cutensor_workspace_retention_f64_shapes", ws_by_id)
        self.assertEqual(len(ws_by_id), 8)
        for row in ws_rows:
            self.assertEqual(set(row["issues"]), {"#2998", "#3010"})
            self.assertIn("#591", row["intent"])
            self.assertEqual(row["regime"], "latency")
            if row["kind"] == "cutensor_workspace_retention":
                self.assertEqual(row["measurement_scope"], "state_diagnostic")
            else:
                self.assertEqual(row["measurement_scope"], "steady_state")
        cases = entries("data/instances/gpu_perf_issues.json")
        for issue, generated in (
            ("#3015", [row["id"] for row in perm_rows]),
            ("#2998", [row["id"] for row in ws_rows]),
        ):
            self.assertEqual(
                {case_id for case_id, case in cases.items() if issue in case["issues"]},
                set(generated),
            )
