"""cpu/latency fixed case: generator, slope, ratio gate, renderer and evo2 cell."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_libtorch_reference as latency  # noqa: E402
import publish_suite_runs  # noqa: E402
import regenerate_report_summaries as regenerate  # noqa: E402
import render_run  # noqa: E402
import report_summary  # noqa: E402


class LatencyRecordDirTest(unittest.TestCase):
    def test_resolves_campaign_paths_and_rejects_escapes_and_worker_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            work = home / "work"
            work.mkdir()
            (work / "escape").symlink_to(home)
            slot = work / "workers" / "slot"
            checkout = slot / "repo"
            sibling = work / "workers" / "other-slot"
            with mock.patch.object(Path, "home", return_value=home):
                self.assertEqual(latency.latency_record_dir(work / "campaign" / "run", checkout),
                                 work / "campaign" / "run")
                self.assertEqual(latency.latency_record_dir(work / "campaign" / "run", home / "projects/repo"),
                                 work / "campaign" / "run")
                for path in (
                    work,
                    work / "campaign",
                    work / "escape" / "run",
                    checkout / "run",
                    slot / "output",
                    sibling / "output",
                    sibling / "repo" / "run",
                ):
                    with self.subTest(path=path), self.assertRaises(ValueError):
                        latency.latency_record_dir(path, checkout)


def load_generator():
    path = ROOT / "scripts/generate_cpu_latency_cases.py"
    spec = importlib.util.spec_from_file_location("generate_cpu_latency_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixed_records(cases, per_op):
    """Deterministic records: elapsed = fixed base + per_op * N, 9 samples."""
    records = []
    for case in cases:
        for backend in latency.LATENCY_ARMS:
            for round_index in range(3):
                for n in case["n_values"]:
                    total = 2000.0 + per_op[backend] * n
                    records.append(
                        {
                            "suite_id": "cpu/latency",
                            "case_id": case["id"],
                            "arm": case["arm"],
                            "backend": backend,
                            "threads": case["threads"],
                            "n": n,
                            "round": round_index,
                            "threads_actual": case["threads"],
                            "backend_thread_budget": case["threads"],
                            "validation_kind": "single_step_exp",
                            "correctness_status": "passed",
                            "samples_ns": [total] * 9,
                        }
                    )
    return records


def add_observed_mhz(records, *, base_mhz=4000.0):
    for index, record in enumerate(records):
        cpu_set = [0] if record["threads"] == 1 else list(range(8))
        observer = [8]
        record["cpu_set"] = cpu_set
        record["observer_cpu_set"] = observer
        record["cpus_allowed_list"] = "0" if record["threads"] == 1 else "0-7"
        record["observed_cpu_mhz_after"] = {
            str(cpu): base_mhz + index + cpu for cpu in (*cpu_set, *observer)
        }


def write_latency_run(run_dir: Path, records: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "samples.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    (run_dir / "run.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "target_profile": "evo2-zen5-16c",
                "suite_id": "cpu/latency",
                "suite_file": "benchmarks/cpu/latency.yaml",
                "timestamp": "2026-01-01T00:00:00Z",
                "tenferro_rs": {
                    "path": "extern/tenferro-rs",
                    "commit": "b" * 40,
                    "dirty": False,
                    "features": ["native"],
                },
                "environment": {"hostname": "evo2"},
                "collection": {
                    "libtorch": {
                        "version": "2.7.0+cpu",
                        "build": "cpu",
                        "at_set_num_threads": [1, 8],
                    },
                    "rounds": 3,
                },
            },
            sort_keys=False,
        )
    )
    (run_dir / "host.yaml").write_text(
        yaml.safe_dump(
            {
                "hostname": "evo2",
                "cpu_model": "AMD Ryzen AI MAX+ 395",
                "scaling_governors": ["performance"],
                "boost": "disabled",
            },
            sort_keys=False,
        )
    )


class CpuLatencyPlanTest(unittest.TestCase):
    def test_generator_matches_checked_in_suite_and_instances(self):
        module = load_generator()
        self.assertEqual(module.main(["--check"]), 0)
        suite, cases = latency.load_latency_plan()
        self.assertEqual(suite["suite_id"], "cpu/latency")
        self.assertEqual(suite["defaults"]["regime"], "latency")
        self.assertEqual(len(cases), 10)
        self.assertEqual(
            {(case["arm"], case["threads"]) for case in cases},
            {
                (arm, threads)
                for arm in (
                    "forward_direct_vs_inference",
                    "forward_eager_untracked",
                    "forward_eager_tracked",
                    "forward_backward_eager_tracked",
                    "backward",
                )
                for threads in (1, 8)
            },
        )
        for case in cases:
            self.assertIn("tenferro-rs#2874", case["refs"])
            self.assertEqual(case["dtype"], "f32")
            self.assertEqual(case["shape"], [2, 2])
            self.assertEqual(case["input"], [0.1, 0.2, 0.3, 0.4])
            self.assertEqual(case["n_values"], [10, 100])
            self.assertEqual(case["at_set_num_threads"], case["threads"])
            self.assertEqual(case["backend_thread_budget"], case["threads"])

    def test_slope_is_exact_across_n_and_ratio_is_tenferro_over_torch(self):
        _, cases = latency.load_latency_plan()
        records = fixed_records(cases, {"tenferro-rs": 1000.0, "libtorch-cpp": 500.0})
        rows = latency.latency_slopes(records, cases)
        self.assertEqual(len(rows), 20)
        for row in rows:
            expected = 1.0 if row["backend"] == "tenferro-rs" else 0.5
            self.assertAlmostEqual(row["per_op_us"], expected, places=12)
            self.assertEqual(row["rounds"], 3)
            self.assertEqual(row["median_ns_by_n"], {
                "10": 2000.0 + (10000.0 if row["backend"] == "tenferro-rs" else 5000.0),
                "100": 2000.0 + (100000.0 if row["backend"] == "tenferro-rs" else 50000.0),
            })
        ratio = latency.latency_ratio_rows(rows, cases)
        self.assertEqual(len(ratio), 10)
        for row in ratio:
            self.assertAlmostEqual(row["tenferro_us"], 1.0, places=12)
            self.assertAlmostEqual(row["libtorch_us"], 0.5, places=12)
            self.assertAlmostEqual(row["ratio"], 2.0, places=12)
        gates = latency.latency_gate_rows(ratio)
        self.assertEqual(len(gates), 10)
        for gate in gates:
            self.assertFalse(gate["blocking"])
            self.assertEqual(gate["max_ratio"], 1.0)
            self.assertEqual(gate["status"], "above_target")
            self.assertEqual(gate["measured_ratio"], 2.0)

    def test_backends_alternate_inside_one_job_for_at_least_three_rounds(self):
        _, cases = latency.load_latency_plan()
        # One 1T case and one 8T case: collection must not run a thread-specific
        # case at every requested thread count.
        cases = [cases[0], cases[1]]
        commands = []

        def fake_run_one(command, _env):
            commands.append(command)
            case_id = command[command.index("--case-id") + 1] if "--case-id" in command else command[command.index("--case") + 1]
            case = next(
                c for c in cases
                if case_id.startswith(c["id"] + "_n")
            )
            n = int(case_id.rsplit("_n", 1)[1])
            threads_req = int(command[command.index("--threads") + 1])
            return {
                "correctness_status": "passed",
                "threads_actual": threads_req,
                "backend_thread_budget": threads_req,
                "cpus_allowed_list": "0" if threads_req == 1 else f"0-{threads_req - 1}",
                "validation_kind": "single_step_exp",
                "max_rel_error": 0.0,
                "samples": [{"elapsed_ns": 1000 * n + 1000, "iterations": 1}],
            }

        with mock.patch.object(latency, "run_one", side_effect=fake_run_one), \
                mock.patch.object(latency, "latency_cpus", side_effect=lambda n, _: (list(range(n)), [8])), \
                mock.patch.object(latency.os, "sched_setaffinity") as set_affinity, \
                mock.patch.object(latency.os, "sched_getaffinity", side_effect=[set(range(9))] + [{8}] * 24), \
                mock.patch.object(latency, "observed_cpu_mhz", return_value={i: 4000.0 for i in range(9)}), \
                mock.patch.object(latency, "print"):
            records = latency.collect_latency(
                cases,
                Path("perf_issue_case"),
                Path("benchmark_libtorch_reference"),
                {},
                cpu=None,
                threads_list=[1, 8],
                rounds=3,
                warmups=0,
                samples=1,
                target_ns=1000,
            )
        # 2 threads x 3 rounds x 2 N x 2 backends = 24 processes.
        self.assertEqual(len(commands), 24)
        self.assertEqual(set_affinity.call_args_list, [mock.call(0, [8]), mock.call(0, list(range(9)))] * 24)
        for threads in (1, 8):
            self.assertEqual(
                sum(1 for record in records if record["threads"] == threads), 12
            )
        for record in records:
            expected_threads = int(record["case_id"].rsplit("_t", 1)[1])
            self.assertEqual(record["threads"], expected_threads)
            self.assertEqual(record["cpu_set"], list(range(expected_threads)))
            self.assertEqual(
                record["cpus_allowed_list"],
                "0" if expected_threads == 1 else f"0-{expected_threads - 1}",
            )
            self.assertEqual(record["command"][1:3], ["-c", ",".join(map(str, range(expected_threads)))])
            self.assertEqual(
                sorted(record["observed_cpu_mhz_after"]), list(range(9))
            )
        for case_id in {record["case_id"] for record in records}:
            self.assertEqual(
                {record["round"] for record in records if record["case_id"] == case_id},
                {0, 1, 2},
            )
        # Round 0 tenferro first, round 1 libtorch first: genuine alternation.
        first_round = [r["backend"] for r in records if r["threads"] == 1 and r["round"] == 0]
        second_round = [r["backend"] for r in records if r["threads"] == 1 and r["round"] == 1]
        self.assertEqual(first_round[:2], ["tenferro-rs", "libtorch-cpp"])
        self.assertEqual(second_round[:2], ["libtorch-cpp", "tenferro-rs"])

    def test_verify_subprocess_cpus_allowed_rejects_mismatch_and_missing(self):
        self.assertEqual(
            latency.verify_subprocess_cpus_allowed(
                {"cpus_allowed_list": "0-7"},
                list(range(8)),
                8,
                case_id="forward_eager_untracked_t8",
                backend="tenferro-rs",
            ),
            "0-7",
        )
        # Job 1014 failure mode: declared 8 threads (0-7), actual Cpus_allowed_list is "0".
        with self.assertRaises(latency.RunError):
            latency.verify_subprocess_cpus_allowed(
                {"cpus_allowed_list": "0"},
                list(range(8)),
                8,
                case_id="forward_eager_untracked_t8",
                backend="tenferro-rs",
            )
        with self.assertRaises(latency.RunError):
            latency.verify_subprocess_cpus_allowed(
                {},
                [0],
                1,
                case_id="forward_eager_untracked_t1",
                backend="libtorch-cpp",
            )

    def test_nonpositive_slope_is_not_published_as_a_measured_ratio(self):
        _, cases = latency.load_latency_plan()
        case = cases[0]
        records = []
        for backend in latency.LATENCY_ARMS:
            for round_index in range(3):
                for n, total in ((10, 5000.0), (100, 5000.0)):
                    records.append({
                        "case_id": case["id"], "arm": case["arm"], "backend": backend,
                        "threads": case["threads"], "n": n, "round": round_index,
                        "samples_ns": [total] * 9, "validation_kind": "single_step_exp",
                    })
        rows = latency.latency_slopes(records, [case])
        for row in rows:
            self.assertIsNone(row["per_op_us"])
            self.assertEqual(row["measurement_status"], "unmeasurable_nonpositive_slope")
        ratio = latency.latency_ratio_rows(rows, [case])
        self.assertIsNone(ratio[0]["ratio"])
        gate = latency.latency_gate_rows(ratio)[0]
        self.assertEqual(gate["status"], "not_measured")

    def test_torch_version_reads_selected_distribution_without_python_torch(self):
        with tempfile.TemporaryDirectory() as directory:
            torch = Path(directory) / "libtorch/share/cmake/Torch"
            torch.mkdir(parents=True)
            (torch / "TorchConfig.cmake").write_text('set(TORCH_VERSION 2.7.0)\n')
            with mock.patch.dict(sys.modules, {"torch": None}):
                self.assertEqual(latency.torch_version(torch), "2.7.0")
            info = latency.torch_build_info(torch, "/tmp/libtorch-cpu.zip")
            self.assertEqual(info["build"], "unknown")
            self.assertEqual(info["zip"], "/tmp/libtorch-cpu.zip")
            with mock.patch.dict("os.environ", {"LIBTORCH_CPU_ZIP_SHA256": "e" * 64}):
                unclaimed = latency.torch_build_info(torch, None)
            self.assertIsNone(unclaimed["zip"])
            self.assertNotIn("zip_name", unclaimed)
            self.assertNotIn("zip_sha256", unclaimed)

    def test_verified_zip_for_torch_dir_requires_matching_extraction_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            zip_file = root / "libtorch-2.15.0+cpu.zip"
            zip_file.write_bytes(b"fake-libtorch-archive")
            unrelated_zip = root / "other.zip"
            unrelated_zip.write_bytes(b"unrelated-archive")
            torch = root / "extract" / "libtorch" / "share" / "cmake" / "Torch"
            torch.mkdir(parents=True)
            # Without .zip-identity marker, archive claim is dropped.
            self.assertIsNone(latency._verified_zip_for_torch_dir(torch, str(zip_file)))
            # Legacy stat-only marker (size:mtime:path) is rejected; a content digest is required.
            marker = root / "extract" / ".zip-identity"
            st = zip_file.stat()
            marker.write_text(
                f"{st.st_size}:{int(st.st_mtime)}:{zip_file}\n", encoding="utf-8"
            )
            self.assertIsNone(latency._verified_zip_for_torch_dir(torch, str(zip_file)))
            # With matching SHA-256 marker, only the matching zip is accepted.
            marker.write_text(latency._file_sha256(zip_file) + "\n", encoding="utf-8")
            self.assertEqual(
                latency._verified_zip_for_torch_dir(torch, str(zip_file)),
                str(zip_file),
            )
            self.assertIsNone(
                latency._verified_zip_for_torch_dir(torch, str(unrelated_zip))
            )

    def test_report_carries_libtorch_build_threads_and_tenferro_pin(self):
        _, cases = latency.load_latency_plan()
        records = fixed_records(cases, {"tenferro-rs": 800.0, "libtorch-cpp": 1000.0})
        rows = latency.latency_slopes(records, cases)
        ratio = latency.latency_ratio_rows(rows, cases)
        gates = latency.latency_gate_rows(ratio)
        host = {
            "hostname": "evo2",
            "cpu_model": "AMD Ryzen AI MAX+ 395",
            "scaling_governors": ["performance"],
            "boost": "disabled",
        }
        rev = "a" * 40
        metadata = {
            "threads": [1, 8],
            "tenferro_commit": rev,
            "torch_version": "2.7.0+cpu",
            "libtorch": {"version": "2.7.0+cpu", "build": "cpu"},
            "rounds": 3,
        }
        report = latency.render_latency_report(ratio, gates, host, metadata, ROOT / "run")
        self.assertIn("LibTorch: `2.7.0+cpu` (build: `cpu`)", report)
        self.assertIn(f"- tenferro-rs: `{rev}`", report)
        self.assertIn(
            f"| `{rev}` | `forward_direct_vs_inference` | 1 | 0.800 | 1.000 | 0.800× | 3 |",
            report,
        )
        self.assertNotIn("| `backward", report)
        self.assertIn(
            f"`{rev}` — Backward breakdown (not an arm), 8T: tenferro 0.800 µs/op",
            report,
        )
        self.assertIn("ATen dispatch and allocation; its ratio is end-to-end", report)
        self.assertIn(
            f"| `{rev}` | `forward_direct_vs_inference_t1` | 1.00× | 0.80× | `met` |",
            report,
        )
        self.assertIn(
            f"| `{rev}` | `forward_direct_vs_inference` | 1 | `tenferro-rs` |",
            report,
        )


class CpuLatencyFrequencyRuleTest(unittest.TestCase):
    def test_active_frequency_check_excludes_idle_and_classifies_active_min(self):
        rule = {"threshold_khz": 2850000, "scaling_min_khz": 2000000}
        def summarize(active_values):
            readings = {str(index + 1): value for index, value in enumerate(active_values)}
            readings["0"] = 2000.0
            record = {
                "case_id": "x",
                "threads": 1,
                "cpu_set": [0, *range(1, len(readings))],
                "observer_cpu_set": [],
                "observed_cpu_mhz_after": readings,
            }
            return latency.summarize_observed_cpu_mhz(
                [record], threads=1, frequency_rule=rule
            )["active_frequency_check"]
        passed = summarize([2900.0])
        self.assertEqual(passed["excluded_idle_readings"], 1)
        self.assertEqual(passed["status"], "pass")
        failed = summarize([2800.0])
        self.assertEqual(failed["status"], "fail")
        inconclusive = summarize([])
        self.assertEqual(inconclusive["status"], "inconclusive")
        self.assertIsNone(inconclusive["active_mhz"])


class CpuLatencyRenderTest(unittest.TestCase):
    def test_render_run_emits_v2_summary_and_per_op_rows(self):
        _, cases = latency.load_latency_plan()
        records = fixed_records(
            [case for case in cases if case["arm"] != "backward"],
            {"tenferro-rs": 1200.0, "libtorch-cpp": 600.0},
        ) + fixed_records(
            [case for case in cases if case["arm"] == "backward"],
            {"tenferro-rs": 3400.0, "libtorch-cpp": 1700.0},
        )
        add_observed_mhz(records)
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "data/results/evo2-zen5-16c/cpu/latency/20260101_000000"
            run_dir.mkdir(parents=True)
            (run_dir / "samples.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records)
            )
            (run_dir / "run.yaml").write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "target_profile": "evo2-zen5-16c",
                        "suite_id": "cpu/latency",
                        "suite_file": "benchmarks/cpu/latency.yaml",
                        "timestamp": "2026-01-01T00:00:00Z",
                        "tenferro_rs": {
                            "path": "extern/tenferro-rs",
                            "commit": "b" * 40,
                            "dirty": False,
                            "features": ["native"],
                        },
                        "environment": {"hostname": "evo2"},
                        "collection": {
                            "libtorch": {
                                "version": "2.15.0+cpu",
                                "build": "cpu",
                                "zip_name": "libtorch-shared-with-deps-2.15.0+cpu.zip",
                                "zip_sha256": "c" * 64,
                                "at_set_num_threads": [1, 8],
                            },
                            "benchmark_commit": "d" * 40,
                            "rounds": 3,
                            "offline_frequency_check": {
                                "threshold_khz": 2850000,
                                "scaling_min_khz": 2000000,
                            },
                        },
                    },
                    sort_keys=False,
                )
            )
            (run_dir / "host.yaml").write_text(
                yaml.safe_dump(
                    {
                        "hostname": "evo2",
                        "cpu_model": "AMD Ryzen AI MAX+ 395",
                        "logical_cpus": 16,
                        "scaling_governors": ["performance"],
                        "boost": "disabled",
                    },
                    sort_keys=False,
                )
            )
            out = Path(directory) / "out"
            render_run.render(run_dir, out)
            document = json.loads((out / "latency.summary.json").read_text())
            schema = json.loads((ROOT / "schemas/report-summary.schema.json").read_text())
            jsonschema.validate(document, schema)
            self.assertEqual(document["schema_version"], 2)
            self.assertEqual(document["unit"], "µs/op")
            self.assertEqual(document["hardware"]["threads"], [1, 8])
            self.assertEqual(
                document["hardware"]["libtorch"]["version"], "2.15.0+cpu"
            )
            rows = {
                (row["case"], row["backend"]): row for row in document["rows"]
            }
            self.assertEqual(
                rows[("forward_direct_vs_inference_t1", "tenferro-rs")]["median"], 1.2
            )
            self.assertEqual(
                rows[("forward_direct_vs_inference_t1", "libtorch-cpp")]["median"], 0.6
            )
            self.assertEqual(set(rows), {
                (f"{arm}_t{threads}", backend)
                for arm in (
                    "forward_direct_vs_inference",
                    "forward_eager_untracked",
                    "forward_eager_tracked",
                    "forward_backward_eager_tracked",
                )
                for threads in (1, 8)
                for backend in ("tenferro-rs", "libtorch-cpp")
            })
            self.assertEqual(rows[("forward_eager_tracked_t1", "tenferro-rs")]["median"], 1.2)
            self.assertEqual(rows[("forward_backward_eager_tracked_t8", "tenferro-rs")]["median"], 1.2)
            sample_row = rows[("forward_eager_tracked_t1", "tenferro-rs")]
            self.assertEqual(next(iter(sample_row)), "tenferro_commit")
            self.assertEqual(sample_row["tenferro_commit"], "b" * 40)
            self.assertEqual(sample_row["harness_commit"], "d" * 40)
            self.assertEqual(sample_row["host"], "evo2")
            self.assertEqual(sample_row["nproc"], 16)
            self.assertEqual(
                sample_row["libtorch_archive_name"],
                "libtorch-shared-with-deps-2.15.0+cpu.zip",
            )
            self.assertEqual(sample_row["libtorch_archive_sha256"], "c" * 64)
            self.assertIn("observed_cpu_mhz_after", document["hardware"])
            self.assertEqual(
                sorted(document["hardware"]["observed_cpu_mhz_after"], key=int),
                ["1", "8"],
            )
            self.assertIn("observed_cpu_mhz_after", rows[("forward_direct_vs_inference_t1", "tenferro-rs")])
            self.assertEqual(
                rows[("forward_direct_vs_inference_t1", "tenferro-rs")]["observed_cpu_mhz_after"]["measured_mhz"]["samples"],
                6,
            )
            report = (out / "report.md").read_text()
            self.assertIn("tenferro / LibTorch", report)
            self.assertIn("`forward_direct_vs_inference_t1`", report)
            self.assertIn("`forward_eager_tracked`", report)
            self.assertIn("`nproc=16`", report)
            self.assertIn("`" + "d" * 40 + "`", report)
            self.assertIn("libtorch-shared-with-deps-2.15.0+cpu.zip", report)
            self.assertEqual(
                sample_row["declared_cpus_allowed_list"],
                "0",
            )
            self.assertEqual(
                rows[("forward_direct_vs_inference_t1", "tenferro-rs")]["cpus_allowed_list"],
                "0",
            )
            self.assertEqual(
                rows[("forward_backward_eager_tracked_t8", "tenferro-rs")]["declared_cpus_allowed_list"],
                "0-7",
            )
            self.assertEqual(
                rows[("forward_backward_eager_tracked_t8", "tenferro-rs")]["cpus_allowed_list"],
                "0-7",
            )
            self.assertIn("Verified subprocess `Cpus_allowed_list`", report)
            self.assertIn("1T=`0`, 8T=`0-7`", report)
            self.assertIn("Observed CPU MHz after subprocess", report)
            self.assertIn("| 1 | 60 | `[0]` |", report)
            self.assertIn("Offline active-only check", report)
            self.assertIn("| 1 | 60 | 0 | 4000.0", report)
            self.assertEqual(
                rows[("forward_direct_vs_inference_t1", "tenferro-rs")][
                    "observed_cpu_mhz_after"
                ]["active_frequency_check"]["status"],
                "pass",
            )
            for threads in (1, 8):
                self.assertIn(
                    f"`{'b' * 40}` — Backward breakdown (not an arm), {threads}T: tenferro 3.400 µs/op, "
                    "LibTorch C++ 1.700 µs/op", report,
                )
            self.assertNotIn("| `backward", report)

    def test_render_run_emits_leading_tenferro_commit_on_missing_rows(self):
        _, cases = latency.load_latency_plan()
        records = [
            record
            for record in fixed_records(cases, {"tenferro-rs": 1200.0, "libtorch-cpp": 600.0})
            if not (
                record["case_id"] == "forward_eager_tracked_t1"
                and record["backend"] == "libtorch-cpp"
            )
        ]
        add_observed_mhz(records)
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "data/results/evo2-zen5-16c/cpu/latency/20260101_000001"
            write_latency_run(run_dir, records)
            out = Path(directory) / "out"
            render_run.render(run_dir, out)
            document = json.loads((out / "latency.summary.json").read_text())
            schema = json.loads((ROOT / "schemas/report-summary.schema.json").read_text())
            jsonschema.validate(document, schema)
            rows = {(row["case"], row["backend"]): row for row in document["rows"]}
            missing_row = rows[("forward_eager_tracked_t1", "libtorch-cpp")]
            self.assertEqual(missing_row["status"], "missing")
            self.assertIsNone(missing_row["median"])
            self.assertFalse(missing_row["verified"])
            self.assertEqual(next(iter(missing_row)), "tenferro_commit")
            self.assertEqual(missing_row["tenferro_commit"], "b" * 40)


class CpuLatencyPublishTest(unittest.TestCase):
    def _records(self):
        _, cases = latency.load_latency_plan()
        records = fixed_records(cases, {"tenferro-rs": 1200.0, "libtorch-cpp": 600.0})
        add_observed_mhz(records)
        return records

    def test_standalone_latency_record_reaches_publisher_without_absolute_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            home = tmp / "home"
            root = tmp / "repo"
            home.mkdir()
            root.mkdir()
            (root / "benchmarks").mkdir()
            (root / "benchmarks/profiles.yaml").write_text(
                "maintained:\n  - evo2-zen5-16c\n", encoding="utf-8"
            )
            run_dir = home / "work/tenferro-latency/evo2-zen5-16c/20260101_000000"
            write_latency_run(run_dir, self._records())
            with mock.patch.object(Path, "home", return_value=home), \
                    mock.patch.object(report_summary, "REPO_ROOT", root):
                written = publish_suite_runs.publish_by_suite(
                    [run_dir],
                    publish=lambda runs: regenerate.publish(runs, root / "result", root),
                )
            page = root / "result/evo2-zen5-16c/cpu/latency.md"
            summary = root / "result/evo2-zen5-16c/cpu/latency.summary.json"
            self.assertEqual(written, [page, summary])
            markdown = page.read_text()
            summary_text = summary.read_text()
            document = json.loads(summary_text)
            self.assertEqual(document["suite_id"], "cpu/latency")
            self.assertTrue(document["source_runs"])
            self.assertEqual(
                document["source_runs"][0]["run"],
                "~/work/tenferro-latency/evo2-zen5-16c/20260101_000000",
            )
            self.assertFalse(Path(document["source_runs"][0]["run"]).is_absolute())
            self.assertNotIn(str(tmp), markdown)
            self.assertNotIn(str(tmp), summary_text)
            self.assertIn("## Observed CPU MHz after subprocess", markdown)

            before = io.StringIO()
            before_err = io.StringIO()
            with mock.patch.object(Path, "home", return_value=home), \
                    mock.patch.object(report_summary, "REPO_ROOT", root), \
                    contextlib.redirect_stdout(before), contextlib.redirect_stderr(before_err):
                status = regenerate.check(root / "result", root)
            self.assertEqual(status, 1)
            self.assertIn("is not tracked by git", before_err.getvalue())

            (root / "benchmarks/unverified-pages.txt").write_text(
                "result/evo2-zen5-16c/cpu/latency.md  # external latency raw record\n",
                encoding="utf-8",
            )
            after = io.StringIO()
            after_err = io.StringIO()
            with mock.patch.object(Path, "home", return_value=home), \
                    mock.patch.object(report_summary, "REPO_ROOT", root), \
                    contextlib.redirect_stdout(after), contextlib.redirect_stderr(after_err):
                status = regenerate.check(root / "result", root)
            self.assertEqual(status, 0, after_err.getvalue())
            self.assertIn(
                "UNVERIFIED result/evo2-zen5-16c/cpu/latency.md", after.getvalue()
            )

    def test_external_latency_record_in_worker_slot_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            home = tmp / "home"
            root = tmp / "repo"
            home.mkdir()
            root.mkdir()
            run_dir = (
                home / "work/workers/other-slot/data/results/evo2-zen5-16c/cpu/latency/20260101_000000"
            )
            write_latency_run(run_dir, self._records())
            with mock.patch.object(Path, "home", return_value=home), \
                    mock.patch.object(report_summary, "REPO_ROOT", root):
                with self.assertRaises(regenerate.PublishError):
                    regenerate.publish([run_dir], root / "result", root)
            self.assertFalse((root / "result").exists())


class Evo2LatencyCellTest(unittest.TestCase):
    def test_latency_cell_is_wired_to_perf_with_one_job_and_threads_1_and_8(self):
        listed = subprocess.run(
            ["bash", str(ROOT / "scripts/evo2/run.sbatch"), "--list-cells"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        rows = {
            parts[0]: parts
            for line in listed.splitlines()
            if line.strip()
            for parts in [line.split("\t")]
        }
        self.assertIn("latency", rows)
        cell, group, threads, suites, budget = rows["latency"]
        self.assertEqual((cell, group, threads, suites), (
            "latency", "latency", "1 8", "cpu/latency"
        ))
        self.assertLessEqual(int(budget), 30)
        text = (ROOT / "scripts/evo2/run.sbatch").read_text()
        self.assertIn('latency) BENCH_RUN_DIR="$latency_run" ./scripts/run_cpu_latency.sh "${thread_list[@]}" ;;', text)

    def test_shell_runner_drops_archive_claim_for_preextracted_torch_dir(self):
        script = (ROOT / "scripts/run_cpu_latency.sh").read_text()
        self.assertIn("Pre-extracted TORCH_DIR: drop archive claims", script)
        self.assertNotIn(
            'elif [[ -z "$LIBTORCH_CPU_ZIP_SHA256" && -f "$LIBTORCH_CPU_ZIP" ]]',
            script,
        )
        # Execute just the Torch-dir / archive resolution block in isolation.
        start = script.index('LIBTORCH_VERSION="${LIBTORCH_VERSION:-2.7.0}"')
        end = script.index('export TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR="$TORCH_DIR"')
        snippet = (
            "set -euo pipefail\n"
            + script[start:end]
            + 'export TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR="$TORCH_DIR"\n'
            + 'printf "ZIP=%s\\nSHA=%s\\nDIR=%s\\n" "$LIBTORCH_CPU_ZIP" "$LIBTORCH_CPU_ZIP_SHA256" "$TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR"\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            unrelated = Path(directory) / "unrelated.zip"
            unrelated.write_bytes(b"not-the-extracted-libtorch")
            preextracted = Path(directory) / "preextracted/share/cmake/Torch"
            preextracted.mkdir(parents=True)
            result = subprocess.run(
                ["bash", "-c", snippet],
                check=True,
                capture_output=True,
                text=True,
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": directory,
                    "PROJECT_DIR": directory,
                    "TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR": str(preextracted),
                    "LIBTORCH_CPU_ZIP": str(unrelated),
                    "LIBTORCH_CPU_ZIP_SHA256": "f" * 64,
                },
            )
            self.assertEqual(
                result.stdout.splitlines(),
                [
                    "ZIP=",
                    "SHA=",
                    f"DIR={preextracted}",
                ],
            )

    def test_shell_runner_uses_python_sha256_fallback_and_reextracts_non_digest_marker(self):
        script = (ROOT / "scripts/run_cpu_latency.sh").read_text()
        start = script.index('LIBTORCH_VERSION="${LIBTORCH_VERSION:-2.7.0}"')
        end = script.index('export TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR="$TORCH_DIR"')
        snippet = (
            "set -euo pipefail\n"
            + script[start:end]
            + 'export TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR="$TORCH_DIR"\n'
            + 'printf "ZIP=%s\\nSHA=%s\\nDIR=%s\\n" "$LIBTORCH_CPU_ZIP" "$LIBTORCH_CPU_ZIP_SHA256" "$TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR"\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            bash_bin = shutil.which("bash")
            self.assertIsNotNone(bash_bin, "bash not found on PATH")
            # Minimal PATH without sha256sum so the shell runner must fall back to $PYTHON hashlib.
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            for tool in ("cat", "mkdir", "rm", "unzip"):
                resolved = shutil.which(tool)
                self.assertIsNotNone(resolved, f"required test tool {tool} not found on PATH")
                (bin_dir / tool).symlink_to(resolved)

            zip_path = tmp / "libtorch-2.15.0+cpu.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr(
                    "libtorch/share/cmake/Torch/TorchConfig.cmake",
                    "set(TORCH_VERSION 2.15.0+cpu)\n",
                )
            expected_sha = latency._file_sha256(zip_path)

            # Without sha256sum, a mismatched LIBTORCH_CPU_ZIP_SHA256 must still fail.
            bad = subprocess.run(
                [bash_bin, "-c", snippet],
                capture_output=True,
                text=True,
                env={
                    "PATH": str(bin_dir),
                    "HOME": str(tmp),
                    "PROJECT_DIR": str(tmp),
                    "PYTHON": sys.executable,
                    "LIBTORCH_CPU_ZIP": str(zip_path),
                    "LIBTORCH_CPU_ZIP_SHA256": "0" * 64,
                },
            )
            self.assertEqual(bad.returncode, 2)
            self.assertIn("does not match sha256", bad.stderr)

            # A legacy stat-only marker must trigger re-extraction and be replaced by the SHA-256 digest.
            extract_dir = tmp / "build" / "libtorch-cpu"
            stale_torch = extract_dir / "libtorch" / "share" / "cmake" / "Torch"
            stale_torch.mkdir(parents=True)
            (stale_torch / "TorchConfig.cmake").write_text("stale\n", encoding="utf-8")
            st = zip_path.stat()
            marker = extract_dir / ".zip-identity"
            marker.write_text(f"{st.st_size}:{int(st.st_mtime)}:{zip_path}\n", encoding="utf-8")

            ok = subprocess.run(
                [bash_bin, "-c", snippet],
                check=True,
                capture_output=True,
                text=True,
                env={
                    "PATH": str(bin_dir),
                    "HOME": str(tmp),
                    "PROJECT_DIR": str(tmp),
                    "PYTHON": sys.executable,
                    "LIBTORCH_CPU_ZIP": str(zip_path),
                    "LIBTORCH_CPU_ZIP_SHA256": expected_sha,
                },
            )
            self.assertEqual(
                ok.stdout.splitlines(),
                [
                    f"ZIP={zip_path}",
                    f"SHA={expected_sha}",
                    f"DIR={stale_torch}",
                ],
            )
            self.assertEqual(marker.read_text(encoding="utf-8").strip(), expected_sha)
            self.assertIn(
                "2.15.0+cpu",
                (stale_torch / "TorchConfig.cmake").read_text(encoding="utf-8"),
            )
            self.assertEqual(
                latency._verified_zip_for_torch_dir(stale_torch, str(zip_path)),
                str(zip_path),
            )

    def test_shell_runner_records_libtorch_zip_build_and_pins(self):
        script = (ROOT / "scripts/run_cpu_latency.sh").read_text()
        for token in (
            "LIBTORCH_CPU_ZIP",
            "TENFERRO_BENCHMARK_LIBTORCH_TORCH_DIR",
            "at_set_num_threads",
            "tenferro_thread_budget",
            "generate_cpu_latency_cases.py --check",
            "--suite cpu/latency",
            "offline_frequency_check",
            "scaling_min_freq",
            "2850000",
        ):
            self.assertIn(token, script)
        self.assertEqual(
            subprocess.run(
                ["bash", "-n", str(ROOT / "scripts/run_cpu_latency.sh")]
            ).returncode,
            0,
        )

    def test_suite_declares_report_only_gates_against_libtorch(self):
        ratio = [
            {
                "case_id": "forward_direct_vs_inference_t1",
                "arm": "forward_direct_vs_inference",
                "threads": 1,
                "ratio": 0.79,
            },
            {
                "case_id": "backward_t8",
                "arm": "backward",
                "threads": 8,
                "ratio": 1.2,
            },
        ]
        gates = latency.latency_gate_rows(ratio)
        self.assertEqual(
            [(gate["case_id"], gate["status"], gate["blocking"]) for gate in gates],
            [
                ("backward_t8", "above_target", False),
                ("forward_direct_vs_inference_t1", "met", False),
            ],
        )
        self.assertTrue(all(gate["source"] == "tenferro-rs#2775" for gate in gates))


if __name__ == "__main__":
    unittest.main()
