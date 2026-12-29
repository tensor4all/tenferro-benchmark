"""The sampled-einsum suites: what is recorded, what is only declared.

`benchmarks/cpu/sampled_einsum.yaml` and `benchmarks/gpu/sampled_einsum.yaml`
both declare rows that carry no number: the 1000-bitstring row and the
gather-free (v1) rows on the host, and every row on a device. Those gaps are the
point of the declaration, so they are also the part most likely to rot: the
schema could stop requiring a reason, a row could quietly become `recorded`
without a runner reaching it, or the GPU suite could start claiming a device
measurement that never happened. The checks below pin the three things that
would make such a claim false.
"""

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import yaml  # noqa: E402

import validate_benchmark_suite as validator  # noqa: E402

CPU_SUITE = ROOT / "benchmarks" / "cpu" / "sampled_einsum.yaml"
GPU_SUITE = ROOT / "benchmarks" / "gpu" / "sampled_einsum.yaml"

# Element sizes in bytes for the storage dtypes `benchmark_cpu_sampled_einsum`
# supports (`peak_gib_planned` scales with element size).
STORAGE_DTYPE_BYTES = {"c64": 8, "c128": 16}

# The plan's live-temporary high-water mark at each bitstring count for n30m14,
# in GiB at 8 B/element (`c64`): 2^31 elements at 10 bitstrings, 3.2e9 from 100
# up. The `--plan-only` report states it as `peak_gib_planned`, so it is checked
# rather than quoted (the issue's 21.89 GiB plan cache sits next to the 24 GiB
# bound), scaled by `storage_dtype` element size.
PLANNED_PEAK_GIB_C64 = {10: 16.0, 100: 24.0, 1000: 24.0}


def expected_planned_peak_gib(case_id: str, samples: int, storage_dtype: str) -> float:
    """Expected `peak_gib_planned` for `(samples, storage_dtype)`."""
    if samples not in PLANNED_PEAK_GIB_C64:
        known = ", ".join(str(count) for count in sorted(PLANNED_PEAK_GIB_C64))
        raise AssertionError(
            f"{case_id}: no PLANNED_PEAK_GIB_C64 expectation for samples={samples} "
            f"(known bitstring counts: {known}); update PLANNED_PEAK_GIB_C64 in "
            f"tests/test_sampled_einsum_suite.py"
        )
    if storage_dtype not in STORAGE_DTYPE_BYTES:
        known = ", ".join(sorted(STORAGE_DTYPE_BYTES))
        raise AssertionError(
            f"{case_id}: unknown storage_dtype={storage_dtype!r} for peak_gib_planned "
            f"(known dtypes: {known})"
        )
    return PLANNED_PEAK_GIB_C64[samples] * (STORAGE_DTYPE_BYTES[storage_dtype] / 8.0)


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def cargo() -> str | None:
    """`cargo`, from PATH or from the default rustup location."""
    found = shutil.which("cargo")
    if found:
        return found
    fallback = Path.home() / ".cargo" / "bin" / "cargo"
    return str(fallback) if fallback.exists() else None


def target_dir() -> Path:
    configured = os.environ.get("CARGO_TARGET_DIR")
    return Path(configured) if configured else ROOT / "target"


@functools.lru_cache(maxsize=None)
def sampled_binary() -> Path:
    """The planner binary, built when it is not there yet.

    `--plan-only` is the only way to see the plan without spending the
    execution, and it is what the declared geometry is checked against, so the
    check runs wherever a Rust toolchain exists instead of only after a local
    `cargo build --release`: CI's `cargo check` never produced the binary, which
    left the "the declaration cannot drift" claim unverified where it was
    asserted. A release binary is preferred; the dev profile is enough for the
    plan (the geometry is a fact of the plan, not of the optimisation level),
    and in CI this build precedes the job's `cargo test` steps so they reuse its
    compiled dependencies. Only a machine without a toolchain skips: a build
    that fails is an error, because the claim this test makes would otherwise go
    unchecked silently.
    """
    for profile in ("release", "debug"):
        binary = target_dir() / profile / "benchmark_cpu_sampled_einsum"
        if binary.exists():
            return binary
    toolchain = cargo()
    if toolchain is None:
        raise unittest.SkipTest("no Rust toolchain: cannot build benchmark_cpu_sampled_einsum")
    try:
        subprocess.run(
            [toolchain, "build", "--bin", "benchmark_cpu_sampled_einsum"],
            cwd=ROOT,
            check=True,
            timeout=1800,
        )
    except subprocess.CalledProcessError as exc:
        raise AssertionError(
            "could not build benchmark_cpu_sampled_einsum, so the declared geometry stays "
            "unchecked: run ./scripts/setup_extern_deps.sh first (the bin depends on "
            "extern/tenferro-rs at the pin) and then this test again"
        ) from exc
    built = target_dir() / "debug" / "benchmark_cpu_sampled_einsum"
    if not built.exists():
        raise AssertionError(f"cargo did not produce {built}")
    return built


def plan_params(block: dict) -> dict:
    """Build the `--plan-only` params payload from a declared `sampled_einsum` block.

    `benchmark_cpu_sampled_einsum` refuses `execution: gather_free` because v1
    has no public selector at this tenferro-rs pin; the plan geometry is shared
    between `gather` and `gather_free`, so `--plan-only` maps only that known
    declared path to `gather` and passes any other value through to fail loudly.
    """
    circuit = block["circuit"]
    execution = block["execution"]
    plan_execution = "gather" if execution == "gather_free" else execution
    return {
        "fixture": block["fixture"],
        "bitstrings": block["samples"],
        "dtype": block["storage_dtype"],
        "execution": plan_execution,
        "qubits": circuit["qubits"],
        "cycles": circuit["cycles"],
        "threads": 1,
    }


@functools.lru_cache(maxsize=None)
def _plan_report_cached(
    fixture: str,
    samples: int,
    storage_dtype: str,
    qubits: int,
    cycles: int,
    plan_execution: str,
) -> dict:
    params = json.dumps(
        {
            "fixture": fixture,
            "bitstrings": samples,
            "dtype": storage_dtype,
            "execution": plan_execution,
            "qubits": qubits,
            "cycles": cycles,
            "threads": 1,
        }
    )
    out = subprocess.run(
        [
            str(sampled_binary()),
            "--case",
            f"plan_b{samples}_{storage_dtype}",
            "--threads",
            "1",
            "--plan-only",
            "--params",
            params,
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    ).stdout
    return json.loads(out)


def plan_report(problem: dict) -> dict:
    """The `--plan-only` report for a declared problem block."""
    params = plan_params(problem["sampled_einsum"])
    return _plan_report_cached(
        params["fixture"],
        params["bitstrings"],
        params["dtype"],
        params["qubits"],
        params["cycles"],
        params["execution"],
    )


def assert_declared_plan(case: unittest.TestCase, problem: dict, report: dict) -> None:
    """Every geometry field a row declares against the plan the binary built."""
    block = problem["sampled_einsum"]
    geometry = block["geometry"]
    case_id = problem["id"]
    case.assertEqual(report["steps"], geometry["steps"], case_id)
    case.assertEqual(report["pair_steps"], geometry["pair_steps"], case_id)
    # The emitted dominant step has to be an instance of the schema's
    # `geometry.dominant` (closed properties, enumerated `kind`), so a
    # pair-dominant plan can be written down and matched: the binary states
    # `kind: pairs` with the chunk count beside it.
    errors = [error.message for error in dominant_validator().iter_errors(report["dominant_step"])]
    case.assertEqual(errors, [], f"{case_id}: the emitted dominant step is not a geometry.dominant")
    for key, declared in geometry["dominant"].items():
        case.assertEqual(report["dominant_step"].get(key), declared, f"{case_id}: dominant.{key}")
    expected_peak = expected_planned_peak_gib(case_id, block["samples"], block["storage_dtype"])
    case.assertAlmostEqual(
        report["peak_gib_planned"],
        expected_peak,
        delta=0.01,
        msg=f"{case_id}: peak_gib_planned",
    )


@functools.lru_cache(maxsize=None)
def dominant_validator():
    """The schema's `geometry.dominant` subschema, as a validator."""
    schema = validator.load_json(validator.SUITE_SCHEMA)
    dominant = schema["$defs"]["sampled_einsum"]["properties"]["geometry"]["properties"]["dominant"]
    return validator.Draft202012Validator(dominant, format_checker=validator.FormatChecker())


def recorded_at(suite: dict, threads: int) -> list[str]:
    """The rows `scripts/run_sampled_einsum.sh` collects at `threads`."""
    rows = []
    for problem in suite["problems"]:
        block = problem.get("sampled_einsum") or {}
        if block.get("status", "recorded") != "recorded":
            continue
        declared = block.get("threads")
        if declared and threads not in declared:
            continue
        rows.append(problem["id"])
    return rows


class SuiteValidationTest(unittest.TestCase):
    def test_both_suites_validate(self):
        for path in (CPU_SUITE, GPU_SUITE):
            self.assertTrue(validator.validate_suite(path), path.name)

    def test_a_pair_dominant_geometry_can_be_declared(self):
        # `geometry.dominant` is closed and enumerates `kind`, and the runner
        # emits `kind: pairs` with the chunk count beside it (src/bin/
        # benchmark_cpu_sampled_einsum.rs). A row whose dominant step is a pair
        # step has to be writable, or a recorded pair-dominant run cannot be
        # matched against its declaration.
        suite = load(CPU_SUITE)
        problem = json.loads(json.dumps(suite["problems"][0]))
        problem["sampled_einsum"]["geometry"] = {
            "steps": 223,
            "pair_steps": 11,
            "dominant": {
                "step": 172,
                "kind": "pairs",
                "chunks": 4,
                "rows_left": 4,
                "rows_right": 4,
                "rows": 16,
                "out_elements": 1073741824,
                "flops": 137438953472.0,
            },
        }
        emitted = problem["sampled_einsum"]["geometry"]["dominant"]
        errors = [error.message for error in dominant_validator().iter_errors(emitted)]
        self.assertEqual(errors, [])
        suite["problems"] = [problem]
        suite_errors = [
            error.message
            for error in validator.Draft202012Validator(
                validator.load_json(validator.SUITE_SCHEMA)
            ).iter_errors(suite)
        ]
        self.assertEqual(suite_errors, [])

    def test_chunks_is_required_for_pairs_and_forbidden_otherwise(self):
        dense_with_chunks = {
            "step": 123,
            "kind": "dense",
            "chunks": 4,
            "out_elements": 1073741824,
            "flops": 137438953472.0,
        }
        dense_errors = [error.message for error in dominant_validator().iter_errors(dense_with_chunks)]
        self.assertTrue(dense_errors, "dense dominant step with chunks must fail schema validation")

        pairs_without_chunks = {
            "step": 172,
            "kind": "pairs",
            "out_elements": 1073741824,
            "flops": 137438953472.0,
        }
        pairs_errors = [error.message for error in dominant_validator().iter_errors(pairs_without_chunks)]
        self.assertTrue(pairs_errors, "pairs dominant step without chunks must fail schema validation")

    def test_planned_peak_expectation_names_missing_entries_and_scales_with_dtype(self):
        self.assertEqual(expected_planned_peak_gib("case_c64", 10, "c64"), 16.0)
        self.assertEqual(expected_planned_peak_gib("case_c128", 10, "c128"), 32.0)
        self.assertEqual(expected_planned_peak_gib("case_c128_100", 100, "c128"), 48.0)
        with self.assertRaisesRegex(AssertionError, r"case_new.*samples=500.*PLANNED_PEAK_GIB_C64"):
            expected_planned_peak_gib("case_new", 500, "c64")
        with self.assertRaisesRegex(AssertionError, r"case_bad_dtype.*storage_dtype='f32'"):
            expected_planned_peak_gib("case_bad_dtype", 10, "f32")

    def test_plan_params_reads_declared_block_fields(self):
        block = {
            "fixture": "data/instances/sampled_einsum/custom",
            "samples": 50,
            "storage_dtype": "c128",
            "execution": "gather_free",
            "circuit": {"qubits": 20, "cycles": 8},
        }
        self.assertEqual(
            plan_params(block),
            {
                "fixture": "data/instances/sampled_einsum/custom",
                "bitstrings": 50,
                "dtype": "c128",
                "execution": "gather",
                "qubits": 20,
                "cycles": 8,
                "threads": 1,
            },
        )
        block_other = dict(block, execution="unknown_path")
        self.assertEqual(plan_params(block_other)["execution"], "unknown_path")

    def test_declared_rows_carry_a_reason(self):
        for path in (CPU_SUITE, GPU_SUITE):
            suite = load(path)
            marker = "not recorded" if suite["suite_id"] == "cpu/sampled_einsum" else "not run on a device yet"
            for problem in suite["problems"]:
                block = problem.get("sampled_einsum") or {}
                if block.get("status") != "declared":
                    continue
                reason = block.get("not_run_reason")
                self.assertTrue(isinstance(reason, str) and reason.strip(), problem["id"])
                self.assertIn(marker, reason.lower(), problem["id"])

class CpuSuiteTest(unittest.TestCase):
    def setUp(self):
        self.suite = load(CPU_SUITE)

    def test_the_runner_collects_only_the_two_small_gather_rows(self):
        self.assertEqual(
            sorted(recorded_at(self.suite, 16)),
            ["n30m14_b100_c64", "n30m14_b10_c64"],
        )
        self.assertEqual(recorded_at(self.suite, 1), ["n30m14_b10_c64"])

    def test_the_recorded_rows_are_the_gathering_path(self):
        for problem in self.suite["problems"]:
            block = problem["sampled_einsum"]
            if block.get("status", "recorded") == "recorded":
                self.assertEqual(block.get("execution"), "gather", problem["id"])

    def test_the_1000_bitstring_row_is_declared_not_recorded(self):
        # tenferro-rs#2850: ~2.4 h per (warmup, run) at the v0 executor's rate.
        problem = {p["id"]: p for p in self.suite["problems"]}["n30m14_b1000_c64"]
        block = problem["sampled_einsum"]
        self.assertEqual(block["samples"], 1000)
        self.assertEqual(block["status"], "declared")
        self.assertIn("2850", block["not_run_reason"])

    def test_both_paths_exist_at_both_bitstring_counts(self):
        pairs = {
            (p["sampled_einsum"]["samples"], p["sampled_einsum"]["execution"])
            for p in self.suite["problems"]
        }
        for samples in (100, 1000):
            for execution in ("gather", "gather_free"):
                self.assertIn((samples, execution), pairs)

    def test_every_row_states_the_circuit_and_the_step_geometry(self):
        # The path is fixed, so 223 steps at every bitstring count; the pair-step
        # count and the dominant step are what the plan builds at that count, and
        # both were read from `--plan-only` rather than guessed: 11 pair steps at
        # 10 bitstrings, 6 from 100 up, and the same dense step 123 dominating by
        # multiply-adds (its cost does not depend on the sample axis).
        pair_steps = {10: 11, 100: 6, 1000: 6}
        dominant = {"step": 123, "kind": "dense", "out_elements": 1073741824, "flops": 137438953472.0}
        for problem in self.suite["problems"]:
            block = problem["sampled_einsum"]
            self.assertEqual(block["circuit"], {"qubits": 30, "cycles": 14}, problem["id"])
            geometry = block["geometry"]
            self.assertEqual(geometry["steps"], 223, problem["id"])
            self.assertEqual(geometry["pair_steps"], pair_steps[block["samples"]], problem["id"])
            self.assertEqual(geometry["dominant"], dominant, problem["id"])

    def test_the_geometry_matches_the_plan_the_binary_prepares(self):
        # `benchmark_cpu_sampled_einsum --plan-only` is the only way a declared
        # geometry can be checked without spending the execution; the recorded
        # rows repeat the same numbers in their JSON. The check builds the
        # binary when it is missing, so it runs in CI rather than only after a
        # local release build (a machine without a toolchain is the only skip).
        for problem in self.suite["problems"]:
            report = plan_report(problem)
            assert_declared_plan(self, problem, report)


class GpuSuiteTest(unittest.TestCase):
    def setUp(self):
        self.suite = load(GPU_SUITE)

    def test_no_row_has_run_on_a_device_yet(self):
        self.assertTrue(self.suite["problems"])
        for problem in self.suite["problems"]:
            block = problem["sampled_einsum"]
            self.assertEqual(block["status"], "declared", problem["id"])
            self.assertIn("not run on a device yet", block["not_run_reason"].lower(), problem["id"])

    def test_the_runner_would_collect_nothing(self):
        self.assertEqual(recorded_at(self.suite, 1), [])
        self.assertEqual(recorded_at(self.suite, 16), [])

    def test_the_declared_plan_and_working_set_match_the_planner(self):
        # The device rows declare the same plan the host prepares (the fixture
        # is the same, and the plan is prepared outside the clock as on the
        # host), so `--plan-only` is also what their geometry and working set
        # are checked against. The working set is the plan's live temporaries:
        # 3.2e9 elements at 100 and 1000 bitstrings, not the 2^31 of the
        # 10-bitstring plan the rows do not present.
        for problem in self.suite["problems"]:
            report = plan_report(problem)
            assert_declared_plan(self, problem, report)
            self.assertAlmostEqual(
                problem["size_elements"],
                report["peak_elements"],
                delta=report["peak_elements"] * 0.01,
                msg=f"{problem['id']}: size_elements is the plan's working set",
            )

    def test_no_device_row_declares_a_host_thread_count(self):
        # `sampled_einsum.threads` selects a host thread count for a runner; no
        # runner reads it for a device row, so a declared `[1]` would read as a
        # measurement setting that does nothing (docs/sampled-einsum-suite.md).
        for problem in self.suite["problems"]:
            self.assertNotIn("threads", problem["sampled_einsum"], problem["id"])

    def test_the_suite_measures_only_and_says_why(self):
        verify = self.suite["defaults"]["verify"]
        self.assertEqual(verify["mode"], "measure_only")
        self.assertTrue(verify["reason"].strip())

    def test_the_declaration_covers_the_same_axes_as_the_host_suite(self):
        pairs = {
            (p["sampled_einsum"]["samples"], p["sampled_einsum"]["execution"])
            for p in self.suite["problems"]
        }
        for samples in (100, 1000):
            for execution in ("gather", "gather_free"):
                self.assertIn((samples, execution), pairs)

    def test_every_row_declares_a_working_set_above_the_family_floor(self):
        import regime_policy

        floor = regime_policy.FAMILY_FLOORS["sampled_einsum"]
        for problem in self.suite["problems"]:
            self.assertGreaterEqual(problem["size_elements"], floor.elements, problem["id"])


class FormatterTest(unittest.TestCase):
    def row(self, **overrides) -> dict:
        row = {
            "case_id": "n30m14_b10_c64",
            "threads": 16,
            "bitstrings": 10,
            "execution": "gather",
            "qubits": 30,
            "cycles": 14,
            "steps": 223,
            "pair_steps": 6,
            "dominant_step": {
                "step": 172,
                "kind": "pairs",
                "chunks": 4,
                "rows_left": 4,
                "rows_right": 4,
                "rows": 16,
                "out_elements": 1073741824,
                "flops": 137438953472.0,
            },
            "median_seconds": 40.0,
            "peak_gib_planned": 16.0,
            "executed_peak_gib": 16.0,
            "gathered_rows": 33554432,
            "chunks": 4,
            "peak_rss_gib": 16.5,
            "fidelity": 0.9999999996,
        }
        row.update(overrides)
        return row

    def test_the_formatter_renders_a_recorded_row(self):
        import format_sampled_einsum_results as formatter

        row = self.row()
        self.assertEqual(formatter.circuit_label(row), "30q × 14c")
        self.assertEqual(formatter.peak_label(row), "16.00 / 16.00")
        step = formatter.step_label(row)
        self.assertIn("223 (6 pair)", step)
        self.assertIn("#172", step)
        self.assertIn("1.07G out", step)
        # A pair-dominant step states its kind and its chunk count separately,
        # which is what the schema enumerates (`kind: pairs`, not `pairs/4_chunks`).
        self.assertIn("pairs", step)
        self.assertIn("4 chunks", step)
        json.dumps(row)  # the row is what the runner writes

    def test_the_gather_counters_are_rendered(self):
        import format_sampled_einsum_results as formatter

        self.assertEqual(formatter.gather_label(self.row()), "33,554,432 / 4")
        # The v1 criterion: a gather-free row is only v1 when it reports zero
        # gathered rows on a workload v0 gathers.
        gather_free = self.row(execution="gather_free", gathered_rows=0, chunks=0)
        self.assertEqual(formatter.gather_label(gather_free), "0 / 0")
        self.assertEqual(formatter.gather_label(self.row(gathered_rows=None)), "-")

    def test_the_page_shows_the_gather_counters(self):
        import format_sampled_einsum_results as formatter

        with tempfile.TemporaryDirectory() as tmp:
            row_path = Path(tmp) / "row.json"
            row_path.write_text(json.dumps(self.row()))
            output = Path(tmp) / "page.md"
            with mock.patch.object(formatter, "collect_cpu_info", return_value={}), mock.patch.object(
                formatter, "cpu_info_markdown", return_value=""
            ):
                argv = sys.argv
                sys.argv = ["format_sampled_einsum_results.py", str(row_path), "--output", str(output)]
                try:
                    self.assertEqual(formatter.main(), 0)
                finally:
                    sys.argv = argv
            page = output.read_text()
        self.assertIn("gathered rows / chunks", page)
        self.assertIn("33,554,432 / 4", page)
        self.assertIn("execute_with_stats().gathered_rows", page)


class SuiteCasesScriptTest(unittest.TestCase):
    def _suite_cases_fn(self) -> str:
        script = (ROOT / "scripts" / "run_sampled_einsum.sh").read_text()
        match = re.search(r"suite_cases\(\)\s*\([\s\S]*?\n\)", script)
        self.assertIsNotNone(match, "suite_cases() subshell definition not found")
        return match.group(0)

    def _run_suite_cases(
        self, suite_file: str, threads: int, tmpdir: str, extra_env: dict | None = None
    ) -> subprocess.CompletedProcess:
        fn = self._suite_cases_fn()
        cmd = (
            f'PYTHON=("{sys.executable}"); '
            f'SUITE_FILE="{suite_file}"; '
            f"{fn}\n"
            f'out="$(suite_cases {threads})"\n'
            f'printf "%s" "$out"'
        )
        env = dict(os.environ, TMPDIR=tmpdir)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", "-euo", "pipefail", "-c", cmd],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_suite_cases_cleans_up_temp_file_on_python_failure(self):
        with tempfile.TemporaryDirectory() as td:
            res = self._run_suite_cases(str(Path(td) / "missing.yaml"), 16, td)
            self.assertNotEqual(res.returncode, 0)
            leaked = list(Path(td).glob("sampled_einsum_cases.*"))
            self.assertEqual(leaked, [], f"leaked temp files on error: {leaked}")

    def test_suite_cases_propagates_mktemp_failure(self):
        with tempfile.TemporaryDirectory() as td:
            bad_tmp = str(Path(td) / "no_such_tmpdir")
            res = self._run_suite_cases(str(CPU_SUITE), 16, bad_tmp)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("mktemp", res.stderr.lower())
            self.assertNotIn("Traceback", res.stderr)

    def test_suite_cases_undeclared_thread_count_reports_declared_on_stderr(self):
        with tempfile.TemporaryDirectory() as td:
            res = self._run_suite_cases(str(CPU_SUITE), 8, td)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout, "")
            self.assertIn("declared: no recorded row", res.stderr)
            self.assertEqual(list(Path(td).glob("sampled_einsum_cases.*")), [])

    def test_suite_cases_case_filter_selects_one_recorded_row(self):
        with tempfile.TemporaryDirectory() as td:
            res = self._run_suite_cases(
                str(CPU_SUITE),
                16,
                td,
                extra_env={"BENCHMARK_SAMPLED_EINSUM_CASE": "n30m14_b100_c64"},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            lines = res.stdout.splitlines()
            self.assertEqual(len(lines), 1, res.stdout)
            self.assertTrue(lines[0].startswith("n30m14_b100_c64\t"))
            self.assertEqual(list(Path(td).glob("sampled_einsum_cases.*")), [])


if __name__ == "__main__":
    unittest.main()
