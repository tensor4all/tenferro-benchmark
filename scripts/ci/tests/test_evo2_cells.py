"""Contracts and offline checks for the evo2 per-cell Slurm path.

One cell is one Slurm job. These tests run the driver, the wait loop, the
aggregator and the worker against fake ``sbatch``/``squeue``/``scontrol``/``ssh``
executables on PATH and temporary directories: nothing here connects to evo2,
submits a job or measures anything. ``sacct`` is intentionally absent from PATH.
"""
from __future__ import annotations

from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
EVO2 = ROOT / "scripts/evo2"
WORKER = EVO2 / "run.sbatch"
SUBMIT = EVO2 / "submit_cells.sh"
WAIT = EVO2 / "wait_cells.sh"
AGGREGATE = EVO2 / "aggregate_cells.sh"

WEEKLY_SUITES = {
    "cpu/einsum",
    "cpu/fft",
    "cpu/small_work",
    "cpu/session_matrix",
    "cpu/overhead_smoke",
    "cpu/public_api",
    "cpu/perf_issues",
    "cpu/latency",
}

FAKE_SBATCH = r"""#!/usr/bin/env bash
set -euo pipefail
n=$(cat "$FAKE_SBATCH_COUNTER" 2>/dev/null || echo 0)
n=$((n + 1))
echo "$n" > "$FAKE_SBATCH_COUNTER"
mkdir -p "$FAKE_SBATCH_DIR"
printf '%s\n' "$@" > "$FAKE_SBATCH_DIR/$n.argv"
echo "1000$n;fakecluster"
"""

# Fake `squeue -h -j IDS -o %i,%T,%M` advancing a per-job state table on each
# poll. Active states (PENDING/RUNNING/CONFIGURING/COMPLETING) are printed;
# terminal or purged jobs leave squeue (and if none are active, exits 1 with
# Slurm's "Invalid job id specified" message).
FAKE_SQUEUE = r"""#!/usr/bin/env bash
set -euo pipefail
ids=""
prev=""
for arg in "$@"; do
    case "$prev" in
        -j|--jobs) ids="$arg" ;;
    esac
    case "$arg" in
        -j=*|--jobs=*) ids="${arg#*=}" ;;
    esac
    prev="$arg"
done
[ -n "$ids" ] || { echo "fake squeue: no -j" >&2; exit 2; }
[ -r "$FAKE_SLURM_STATES" ] || { echo "fake squeue: no state table" >&2; exit 1; }
printf 'squeue %s\n' "$*" >> "$FAKE_SQUEUE_CALLS"
mkdir -p "$FAKE_SLURM_COUNTER" "$FAKE_SLURM_CURRENT"
IFS=',' read -r -a wanted <<< "$ids"
emitted=0
for job in "${wanted[@]}"; do
    mapfile -t lines < <(awk -v job="$job" '$1 == job' "$FAKE_SLURM_STATES")
    if (( ${#lines[@]} == 0 )); then
        rm -f "$FAKE_SLURM_CURRENT/$job"
        continue
    fi
    counter_file="$FAKE_SLURM_COUNTER/$job"
    index=0
    [[ -r "$counter_file" ]] && index="$(cat "$counter_file")"
    last=$(( ${#lines[@]} - 1 ))
    (( index <= last )) || index="$last"
    line="${lines[$index]}"
    next=$(( index + 1 ))
    (( next <= last )) || next="$last"
    echo "$next" > "$counter_file"
    printf '%s\n' "$line" > "$FAKE_SLURM_CURRENT/$job"
    read -r _job state exit_code elapsed <<< "$line"
    case "${state%+}" in
        PENDING|RUNNING|CONFIGURING|COMPLETING|SUSPENDED)
            printf '%s,%s,%s\n' "$job" "$state" "$elapsed"
            emitted=$((emitted + 1))
            ;;
    esac
done
if (( emitted == 0 )); then
    echo "slurm_load_jobs error: Invalid job id specified" >&2
    exit 1
fi
"""

# Fake `scontrol show job -o <jid>`: serves the current state written by
# FAKE_SQUEUE (or the first table entry if queried directly). Jobs marked
# PURGED or absent from the table exit 1 with "Invalid job id specified" so
# wait_cells.sh falls back to jobcomp.log.
FAKE_SCONTROL = r"""#!/usr/bin/env bash
set -euo pipefail
printf 'scontrol %s\n' "$*" >> "$FAKE_SCONTROL_CALLS"
jid="${@: -1}"
line=""
if [[ -r "$FAKE_SLURM_CURRENT/$jid" ]]; then
    line="$(cat "$FAKE_SLURM_CURRENT/$jid")"
elif [[ -r "$FAKE_SLURM_STATES" ]]; then
    line="$(awk -v job="$jid" '$1 == job { print; exit }' "$FAKE_SLURM_STATES")"
fi
if [[ -z "$line" ]]; then
    echo "slurm_load_jobs error: Invalid job id specified" >&2
    exit 1
fi
read -r _job state exit_code elapsed <<< "$line"
if [[ "$state" == "PURGED" ]]; then
    echo "slurm_load_jobs error: Invalid job id specified" >&2
    exit 1
fi
printf 'JobId=%s JobName=tenferro-evo2-cell JobState=%s ExitCode=%s RunTime=%s\n' \
    "$jid" "$state" "$exit_code" "$elapsed"
"""

FAKE_HOSTNAME = r"""#!/usr/bin/env bash
printf '%s\n' "${FAKE_HOSTNAME:-EVO-X2}"
"""

# Fake `ssh` that records the full argv (including -o options), strips options
# and host, and runs the remote command (supporting builtins like `command -v`).
FAKE_SSH = r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_SSH_CALLS"
while (( $# > 0 )); do
    case "$1" in
        -o|-p|-i|-F|-l) shift 2 ;;
        -*) shift ;;
        *) break ;;
    esac
done
host="$1"
shift
"$@"
"""

CELLS_TSV = "\n".join(
    [
        "fast\tfft\t1 4 8\tcpu/fft\t5",
        "edge\tfft\t1\tcpu/fft\t30",
        "over\tsmall_work\t1\tcpu/small_work\t31",
        "long\tsmall_work\t1\tcpu/small_work\t45",
    ]
) + "\n"


def write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def worker_cells() -> list[list[str]]:
    result = subprocess.run(
        ["bash", str(WORKER), "--list-cells"],
        env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    rows = []
    for line in result.stdout.splitlines():
        if line.strip():
            rows.append(line.split("\t"))
    return rows


# The case_status.json producers are never listed here: the worker's validator
# and these tests share the runner-source scan.
sys.path.insert(0, str(EVO2))
import case_status_producers as producer_scan  # noqa: E402


def suite_runners() -> dict[str, str]:
    return producer_scan.suite_runners(ROOT, WORKER)


def case_status_suites() -> set[str]:
    return producer_scan.producer_suites(ROOT, WORKER)


def validator_requires(suite: str, checkout: Path) -> int:
    """Exit code of suite_requires_case_status run inside a checkout."""
    script = (
        f'EVO2_SBATCH_SOURCE_ONLY=1 source "{WORKER}"\n'
        'suite_requires_case_status "$1"\n'
    )
    result = subprocess.run(
        ["bash", "-c", script, "validator", f"/results/profile/{suite}/run"],
        cwd=checkout, env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
        capture_output=True, text=True,
    )
    return result.returncode


class CaseStatusContractTest(unittest.TestCase):
    def test_no_rust_source_names_case_status(self):
        # The scan reads scripts/ only; a Rust producer would be invisible to it.
        sources = list((ROOT / "src").rglob("*.rs"))
        self.assertTrue(sources)
        self.assertEqual(
            [str(path) for path in sources if "case_status" in producer_scan.code_of(path)], [],
            "teach case_status_producers.py to scan Rust before a binary writes case_status.json",
        )

    def test_validator_requires_case_status_exactly_for_the_real_producers(self):
        suites = suite_runners()
        codes = {suite: validator_requires(suite, ROOT) for suite in suites}
        self.assertLessEqual(set(codes.values()), {0, 1}, codes)
        produced = case_status_suites()
        self.assertTrue(WEEKLY_SUITES <= set(suites), sorted(suites))
        self.assertTrue(produced, "no producer found: the source scan is broken")
        self.assertEqual({suite for suite, code in codes.items() if code == 0}, produced)


class CaseStatusScanFailsClosedTest(unittest.TestCase):
    """A copy of the runner sources with a new producer slipped in."""

    OBFUSCATED = 'from pathlib import Path\nPath("case_" + "status" + ".json").write_text("{}")\n'

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.checkout = Path(tmp.name)
        for name in ("scripts", "mwe"):
            shutil.copytree(ROOT / name, self.checkout / name,
                            ignore=shutil.ignore_patterns("__pycache__"))
        self.assertNotIn("cpu/fft", self.scan())

    def scan(self) -> set[str]:
        return producer_scan.producer_suites(self.checkout, self.checkout / "scripts/evo2/run.sbatch")

    def append(self, name: str, text: str) -> None:
        with (self.checkout / name).open("a", encoding="utf-8") as handle:
            handle.write(text)

    def assert_scan_refuses(self, message: str) -> None:
        with self.assertRaisesRegex(producer_scan.ScanError, message):
            self.scan()
        # The worker must not read a failed scan as "not a producer".
        self.assertEqual(validator_requires("cpu/fft", self.checkout), 2)

    def test_an_unknown_imported_module_is_refused(self):
        self.append("scripts/sneaky_status.py", self.OBFUSCATED)
        self.append("scripts/benchmark_cpu_fft_python.py", "\nimport sneaky_status\n")
        self.assert_scan_refuses("scripts/sneaky_status.py")

    def test_an_unknown_invoked_script_is_refused(self):
        self.append("scripts/sneaky_status.py", self.OBFUSCATED)
        self.append("scripts/run_cpu_fft.sh", '\npython3 "$SCRIPT_DIR/sneaky_status.py"\n')
        self.assert_scan_refuses("scripts/sneaky_status.py")

    def test_an_unknown_module_run_with_dash_m_is_refused(self):
        self.append("scripts/sneaky_status.py", self.OBFUSCATED)
        self.append("scripts/run_cpu_fft.sh", "\npython3 -m sneaky_status\n")
        self.assert_scan_refuses("scripts/sneaky_status.py")

    def refuse_from_python(self, name: str, source: str, message: str) -> None:
        path = self.checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.OBFUSCATED, encoding="utf-8")
        self.append("scripts/benchmark_cpu_fft_python.py", source)
        self.assert_scan_refuses(message)

    def test_an_unknown_package_is_followed_into_its_init(self):
        self.refuse_from_python(
            "scripts/sneaky/__init__.py", "\nimport sneaky\n", "scripts/sneaky/__init__.py")

    def test_an_import_from_an_unlisted_sys_path_directory_is_refused(self):
        self.refuse_from_python("tools/sneaky_status.py", "\nimport sneaky_status\n", "sneaky_status")

    def test_a_dash_m_list_in_a_python_subprocess_is_followed(self):
        self.refuse_from_python(
            "scripts/sneaky_status.py",
            '\nimport subprocess\nsubprocess.run(["python3", "-m", "sneaky_status"])\n',
            "scripts/sneaky_status.py")

    def test_an_invoked_script_without_a_suffix_is_followed(self):
        path = self.checkout / "scripts/sneaky_status"
        path.write_text("#!/usr/bin/env python3\n" + self.OBFUSCATED, encoding="utf-8")
        self.append("scripts/run_cpu_fft.sh", '\n"$SCRIPT_DIR/sneaky_status"\n')
        self.assert_scan_refuses("scripts/sneaky_status")

    def test_a_new_step_behind_a_cut_edge_file_is_still_followed(self):
        self.append("scripts/sneaky_status.py", self.OBFUSCATED)
        self.append("scripts/publish_run.sh", '\npython3 "$SCRIPT_DIR/sneaky_status.py"\n')
        self.assert_scan_refuses("scripts/sneaky_status.py")

    def test_a_dynamic_import_is_refused(self):
        self.append("scripts/benchmark_cpu_fft_python.py", "\n__import__(chr(120))\n")
        self.assert_scan_refuses("dynamic import")

    def test_a_listed_non_producer_that_starts_writing_is_refused(self):
        self.append("scripts/benchmark_cpu_fft_python.py", "\nwrite = cs.write_case_status\n")
        self.assert_scan_refuses("listed as a non-producer")

    def test_a_new_visible_producer_reaches_the_validator(self):
        self.append("scripts/new_status.py", 'NAME = "case_status.json"\n')
        self.append("scripts/benchmark_cpu_fft_python.py", "\nimport new_status\n")
        self.assertIn("cpu/fft", self.scan())
        self.assertEqual(validator_requires("cpu/fft", self.checkout), 0)


class CellTableTest(unittest.TestCase):
    def test_worker_lists_the_cell_table_outside_slurm(self):
        rows = worker_cells()
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(len(row), 5, row)
            cell, group, threads, suites, budget = row
            self.assertRegex(cell, r"^[a-z0-9_]+(-t[0-9]+)?$")
            self.assertTrue(group)
            self.assertTrue(suites.startswith("cpu/"))
            self.assertGreater(int(budget), 0, f"{cell}: declared budget must be positive")
            for count in threads.split():
                self.assertRegex(count, r"^[0-9]+$")
        ids = [row[0] for row in rows]
        self.assertEqual(len(ids), len(set(ids)), f"duplicate cell ids: {ids}")

    def test_every_thread_count_is_a_row_of_the_shared_profile(self):
        # The cells collect thread rows the profile declares, so a row removed
        # from campaign_toolkit's `evo2-zen5-16c` profile must fail here rather
        # than silently run an undeclared CPU set.
        from campaign_toolkit.descriptor import shared_profile

        profile = shared_profile("evo2-zen5-16c")
        declared = {int(row["threads"]) for row in profile["thread_rows"]}
        used = set()
        for row in worker_cells():
            cell, _group, threads, _suites, _budget = row
            for count in threads.split():
                used.add(int(count))
        self.assertTrue(used <= declared, f"{sorted(used)} not declared by the profile ({sorted(declared)})")
        # 16T is not part of the weekly set; the weekly set is the 1T/4T/8T rows.
        self.assertNotIn(16, used)

    def test_cells_collect_exactly_the_weekly_suites(self):
        suites = set()
        for row in worker_cells():
            suites |= {suite for suite in row[3].split(",") if suite}
        self.assertEqual(suites, WEEKLY_SUITES)

    def test_both_partitions_are_reachable(self):
        budgets = [int(row[4]) for row in worker_cells()]
        self.assertTrue(any(budget <= 30 for budget in budgets), "no cell fits the perf partition")
        self.assertTrue(any(budget > 30 for budget in budgets), "no cell needs the bench partition")

    def test_unknown_cell_and_mode_are_refused(self):
        for argv in (["--cell", "nope"], ["main", "extra"]):
            result = subprocess.run(
                ["bash", str(WORKER), *argv],
                env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2, argv)
            self.assertIn("ERROR", result.stderr)

    def test_cell_partition_budget_guard_boundary(self):
        script = (
            "set -euo pipefail\n"
            f'EVO2_SBATCH_SOURCE_ONLY=1 source "{WORKER}"\n'
            'assert_cell_partition "$1" cell "$2"\n'
        )
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}
        for partition, budget, expected in (
            ("perf", "30", 0),
            ("perf", "31", 2),
            ("bench", "31", 0),
            ("bench", "600", 0),
            ("perf", "0", 2),
            ("perf", "", 2),
        ):
            result = subprocess.run(
                ["bash", "-c", script, "guard", partition, budget],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, expected, f"{partition}/{budget}: {result.stderr}")
            if expected:
                self.assertIn("ERROR", result.stderr)

    def test_worker_refuses_a_cell_outside_slurm(self):
        result = subprocess.run(
            ["bash", str(WORKER), "--cell", "overhead_smoke"],
            env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("SLURM_JOB_ID", result.stderr)


class FakeClusterTest(unittest.TestCase):
    """A temporary PATH with fake sbatch/squeue/scontrol (no sacct) and a scratch run dir."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        write_executable(self.bin / "sbatch", FAKE_SBATCH)
        write_executable(self.bin / "squeue", FAKE_SQUEUE)
        write_executable(self.bin / "scontrol", FAKE_SCONTROL)
        write_executable(self.bin / "hostname", FAKE_HOSTNAME)
        (self.tmp / "home").mkdir()
        self.jobcomp_log = self.tmp / "jobcomp.log"
        self.env = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": str(self.tmp / "home"),
            "FAKE_SBATCH_COUNTER": str(self.tmp / "sbatch.counter"),
            "FAKE_SBATCH_DIR": str(self.tmp / "sbatch"),
            "FAKE_SLURM_STATES": str(self.tmp / "slurm.states"),
            "FAKE_SLURM_COUNTER": str(self.tmp / "slurm.counter"),
            "FAKE_SLURM_CURRENT": str(self.tmp / "slurm.current"),
            "FAKE_SQUEUE_CALLS": str(self.tmp / "squeue.calls"),
            "FAKE_SCONTROL_CALLS": str(self.tmp / "scontrol.calls"),
            "EVO2_JOBCOMP_LOG": str(self.jobcomp_log),
            # The drivers default to SSH to the resolved bench host; these tests
            # exercise the local path explicitly.
            "EVO2_SSH": "",
            "BENCH_TOOLKIT_PYTHON": sys.executable,
            # The cold-build allowance is exercised by its own tests; keep the
            # table-driven partition expectations below unaffected by it.
            "EVO2_BUILD_ALLOWANCE_MINUTES": "0",
        }
        self.cells_file = self.tmp / "cells.tsv"
        self.cells_file.write_text(CELLS_TSV, encoding="utf-8")
        self.env["EVO2_CELLS"] = str(self.cells_file)
        self.run_dir = self.tmp / "run"

    def tearDown(self):
        self._tmp.cleanup()

    def run_script(self, script: Path, *args: str, extra_env: dict | None = None):
        env = dict(self.env)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(script), *args],
            env=env,
            capture_output=True,
            text=True,
        )

    def submitted_argv(self) -> list[list[str]]:
        directory = Path(self.env["FAKE_SBATCH_DIR"])
        if not directory.is_dir():
            return []
        files = sorted(directory.glob("*.argv"), key=lambda path: int(path.stem))
        return [path.read_text(encoding="utf-8").splitlines() for path in files]

    def manifest_rows(self) -> list[list[str]]:
        manifest = self.run_dir / "manifest.tsv"
        self.assertTrue(manifest.is_file(), f"{manifest} was not written")
        rows = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                rows.append(line.split("\t"))
        return rows

    def write_states(self, lines: list[str]) -> None:
        Path(self.env["FAKE_SLURM_STATES"]).write_text("\n".join(lines) + "\n", encoding="utf-8")


class SubmitCellsTest(FakeClusterTest):
    def test_partition_time_limit_and_argv_per_cell(self):
        result = self.run_script(SUBMIT, "--run-dir", str(self.run_dir),
                                 "--cells", "fast,edge,over,long")
        self.assertEqual(result.returncode, 0, result.stderr)
        argv_list = self.submitted_argv()
        self.assertEqual(len(argv_list), 4, result.stdout)

        expected = [
            ("fast", "perf", "00:15:00", "5"),
            ("edge", "perf", "00:30:00", "30"),   # budget 30 + margin, capped at 30
            ("over", "bench", "00:41:00", "31"),
            ("long", "bench", "00:55:00", "45"),
        ]
        for argv, (cell, partition, limit, budget) in zip(argv_list, expected):
            self.assertEqual(argv[0], "--parsable")  # sbatch is argv[0] of its own process
            self.assertIn("--parsable", argv)
            self.assertIn("--exclusive", argv)
            self.assertIn("--nodes=1", argv)
            self.assertIn("--ntasks=1", argv)
            self.assertIn("--cpus-per-task=16", argv)
            self.assertIn("--mem=29000M", argv)
            self.assertIn(f"--partition={partition}", argv)
            self.assertIn(f"--time={limit}", argv)
            self.assertIn(f"--job-name=tenferro-evo2-{cell}", argv)
            self.assertIn(f"--chdir={ROOT}", argv)
            self.assertIn(f"--output={self.run_dir}/logs/{cell}.%j.log", argv)
            self.assertIn(
                f"--export=ALL,BENCHMARK_RAW_ONLY=1,EVO2_RUN_DIR={self.run_dir},EVO2_REPO_DIR={ROOT}", argv
            )
            self.assertEqual(argv[-3:], [str(WORKER), "--cell", cell])
            self.assertIn(f"budget={budget}m", result.stdout)

        # The perf partition never gets more than 30 minutes of walltime.
        for argv, (_cell, partition, limit, _budget) in zip(argv_list, expected):
            if partition == "perf":
                self.assertLessEqual(_hhmmss(limit), 1800, argv)

    def test_manifest_and_cells_snapshot(self):
        result = self.run_script(SUBMIT, "--run-dir", str(self.run_dir),
                                 "--cells", "fast,over")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = self.manifest_rows()
        self.assertEqual(
            rows,
            [
                ["fast", "10001", "perf", "00:15:00", "5"],
                ["over", "10002", "bench", "00:41:00", "31"],
            ],
        )
        manifest = (self.run_dir / "manifest.tsv").read_text(encoding="utf-8")
        self.assertTrue(manifest.startswith("# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n"))
        snapshot = (self.run_dir / "cells.tsv").read_text(encoding="utf-8")
        self.assertEqual(snapshot, CELLS_TSV)
        self.assertTrue((self.run_dir / "logs").is_dir())
        self.assertTrue((self.run_dir / "cells").is_dir())
        self.assertIn(f"wait:    scripts/evo2/wait_cells.sh {self.run_dir}", result.stdout)

    def test_resubmitting_the_same_run_dir_only_adds_missing_cells(self):
        first = self.run_script(SUBMIT, "--run-dir", str(self.run_dir), "--cells", "fast,edge")
        self.assertEqual(first.returncode, 0, first.stderr)
        second = self.run_script(SUBMIT, "--run-dir", str(self.run_dir), "--cells", "fast,edge,over")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(len(self.submitted_argv()), 3)
        self.assertIn("skip cell=fast (already in ", second.stdout)
        self.assertEqual([row[0] for row in self.manifest_rows()], ["fast", "edge", "over"])
        self.assertIn("submitted=1 skipped=2", second.stdout)

    def test_a_cell_without_a_usable_budget_submits_nothing(self):
        self.cells_file.write_text("zero\tfft\t1\tcpu/fft\t0\n", encoding="utf-8")
        result = self.run_script(SUBMIT, "--run-dir", str(self.run_dir))
        self.assertEqual(result.returncode, 2)
        self.assertIn("refusing to guess a partition", result.stderr)
        self.assertEqual(self.submitted_argv(), [])
        self.assertFalse((self.run_dir / "manifest.tsv").exists())

    def test_unknown_cell_submits_nothing(self):
        result = self.run_script(SUBMIT, "--run-dir", str(self.run_dir), "--cells", "nope")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown cell 'nope'", result.stderr)
        self.assertEqual(self.submitted_argv(), [])

    def test_dry_run_prints_without_submitting(self):
        result = self.run_script(SUBMIT, "--run-dir", str(self.run_dir), "--dry-run",
                                 "--cells", "fast")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.submitted_argv(), [])
        self.assertIn("--partition=perf", result.stdout)
        self.assertFalse((self.run_dir / "manifest.tsv").exists())

    def test_raw_only_can_be_turned_off_for_a_per_cell_publish(self):
        result = self.run_script(SUBMIT, "--run-dir", str(self.run_dir), "--cells", "fast",
                                 extra_env={"BENCHMARK_RAW_ONLY": "0"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            f"--export=ALL,BENCHMARK_RAW_ONLY=0,EVO2_RUN_DIR={self.run_dir},EVO2_REPO_DIR={ROOT}",
            self.submitted_argv()[0],
        )

    def test_perf_limit_can_only_be_lowered(self):
        result = self.run_script(SUBMIT, "--list", "--cells", "edge",
                                 extra_env={"EVO2_PERF_MAX_MINUTES": "20"})
        self.assertEqual(result.returncode, 0, result.stderr)
        # 30 declared minutes no longer fit a 20-minute perf partition: the cell
        # goes to bench instead of running on perf past its limit.
        self.assertIn("edge\tbench\t00:40:00\t30m\tcpu/fft", result.stdout)

    def test_list_shows_first_cell_cold_build_relocation(self):
        result = self.run_script(
            SUBMIT, "--list", "--cells", "fast,edge",
            extra_env={"EVO2_BUILD_ALLOWANCE_MINUTES": "20"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.strip().splitlines()
        self.assertEqual(len(lines), 2, lines)
        # First cell gets 5 + 10 + 20 = 35m and relocates from perf to bench.
        self.assertEqual(
            lines[0],
            "fast\tbench\t00:35:00\t5m\tcpu/fft\tcold-build (+20m, relocated perf->bench)",
        )
        # Second cell reuses the warm build on perf.
        self.assertEqual(lines[1], "edge\tperf\t00:30:00\t30m\tcpu/fft")

        # Once a run dir already has a submitted cell, --list reflects the warm state.
        self.run_dir.mkdir()
        (self.run_dir / "manifest.tsv").write_text(
            "# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n"
            "over\t10001\tbench\t00:41:00\t31\n",
            encoding="utf-8",
        )
        warm = self.run_script(
            SUBMIT, "--list", "--run-dir", str(self.run_dir), "--cells", "fast",
            extra_env={"EVO2_BUILD_ALLOWANCE_MINUTES": "20"},
        )
        self.assertEqual(warm.returncode, 0, warm.stderr)
        self.assertEqual(warm.stdout.strip(), "fast\tperf\t00:15:00\t5m\tcpu/fft")

    def test_force_resubmits_a_recorded_cell_and_replaces_its_row(self):
        first = self.run_script(SUBMIT, "--run-dir", str(self.run_dir),
                                "--cells", "fast,edge")
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual([row[0] for row in self.manifest_rows()], ["fast", "edge"])

        stale_runs = self.run_dir / "cells/fast.runs"
        stale_runs.write_text("/stale/run\n", encoding="utf-8")
        retry = self.run_script(SUBMIT, "--run-dir", str(self.run_dir),
                                "--cells", "fast", "--force")
        self.assertEqual(retry.returncode, 0, retry.stderr)
        self.assertEqual(len(self.submitted_argv()), 3)
        # The retry is a real sbatch invocation, not a skip of the manifest row.
        self.assertEqual(self.submitted_argv()[-1][-3:], [str(WORKER), "--cell", "fast"])
        self.assertIn("resubmitted cell=fast job=10003", retry.stdout)
        self.assertEqual(
            [row[0] for row in self.manifest_rows()], ["fast", "edge"],
        )
        rows = {row[0]: row for row in self.manifest_rows()}
        self.assertEqual(rows["fast"], ["fast", "10003", "perf", "00:15:00", "5"])
        self.assertEqual(rows["edge"], ["edge", "10002", "perf", "00:30:00", "30"])
        # A retry must not leave the previous attempt's run list for the aggregator.
        self.assertFalse(stale_runs.exists())

        # Without --force the manifest still wins.
        again = self.run_script(SUBMIT, "--run-dir", str(self.run_dir), "--cells", "fast")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("skip cell=fast", again.stdout)
        self.assertEqual(len(self.submitted_argv()), 3)

    def test_force_requires_explicit_cells(self):
        result = self.run_script(SUBMIT, "--run-dir", str(self.run_dir), "--force")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--force needs --cells", result.stderr)
        self.assertEqual(self.submitted_argv(), [])

    def test_the_production_table_path_submits_every_cell(self):
        # Every other test feeds EVO2_CELLS; this runs the real
        # `run.sbatch --list-cells` production path end to end.
        result = self.run_script(SUBMIT, "--run-dir", str(self.run_dir),
                                 extra_env={"EVO2_CELLS": ""})
        self.assertEqual(result.returncode, 0, result.stderr)
        argv_list = self.submitted_argv()
        rows = self.manifest_rows()
        self.assertEqual(len(argv_list), len(worker_cells()))
        self.assertEqual(len(rows), len(worker_cells()))
        self.assertEqual(rows[0][0], "einsum-t1")
        self.assertEqual((rows[0][2], rows[0][3]), ("bench", "00:55:00"))
        self.assertEqual(rows[-1][0], "latency")
        self.assertIn("--partition=perf", argv_list[3])  # fft: the first perf cell
        self.assertIn("--time=00:30:00", argv_list[3])

    def test_the_first_cell_of_a_fresh_run_pays_the_cold_build(self):
        result = self.run_script(
            SUBMIT, "--run-dir", str(self.run_dir), "--cells", "fast",
            extra_env={"EVO2_BUILD_ALLOWANCE_MINUTES": "20"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = self.submitted_argv()[0]
        # 5 min collection + 10 min margin + 20 min cold build = 35 min, which
        # no longer fits perf: the cell that warms the build goes to bench.
        self.assertIn("--partition=bench", argv)
        self.assertIn("--time=00:35:00", argv)
        self.assertEqual(self.manifest_rows()[0][2:], ["bench", "00:35:00", "5"])

        # The next cell reuses the warm build and keeps its perf routing.
        second = self.run_script(
            SUBMIT, "--run-dir", str(self.run_dir), "--cells", "edge",
            extra_env={"EVO2_BUILD_ALLOWANCE_MINUTES": "20"},
        )
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("--partition=perf", self.submitted_argv()[1])
        self.assertIn("--time=00:30:00", self.submitted_argv()[1])

    def test_the_driver_sends_sbatch_and_wait_over_ssh_with_preflight_and_batch_options(self):
        ssh_calls = self.tmp / "ssh.calls"
        write_executable(self.bin / "ssh", FAKE_SSH)
        remote_run_dir = self.tmp / "remote-run"
        extra = {
            "EVO2_SSH": "evo2",
            "EVO2_REMOTE_RUN_DIR": str(remote_run_dir),
            "FAKE_SSH_CALLS": str(ssh_calls),
        }
        result = self.run_script(SUBMIT, "--run-dir", str(self.run_dir),
                                 "--cells", "fast", extra_env=extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.manifest_rows()[0][:2], ["fast", "10001"])
        self.assertTrue((remote_run_dir / "logs").is_dir())
        self.assertTrue((remote_run_dir / "cells").is_dir())
        calls = ssh_calls.read_text(encoding="utf-8").splitlines()
        self.assertTrue(
            any(call.startswith("-o BatchMode=yes -o ConnectTimeout=10 evo2 command -v sbatch") for call in calls),
            calls,
        )
        self.assertTrue(
            any(call.startswith("-o BatchMode=yes -o ConnectTimeout=10 evo2 sbatch --parsable") for call in calls),
            calls,
        )
        self.assertIn(f"--output={remote_run_dir}/logs/fast.%j.log", self.submitted_argv()[0])

        self.write_states(["10001 COMPLETED 0:0 00:12:31"])
        result = self.run_script(WAIT, str(self.run_dir), "--once", extra_env=extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = ssh_calls.read_text(encoding="utf-8").splitlines()
        self.assertTrue(
            any(call.startswith("-o BatchMode=yes -o ConnectTimeout=10 evo2 squeue -h -j 10001") for call in calls),
            calls,
        )
        self.assertTrue(
            any(call.startswith("-o BatchMode=yes -o ConnectTimeout=10 evo2 scontrol show job -o 10001") for call in calls),
            calls,
        )

    def test_ssh_preflight_refuses_missing_remote_sbatch_before_submitting(self):
        ssh_calls = self.tmp / "ssh.calls"
        # Fake ssh that executes commands against a PATH lacking sbatch.
        write_executable(self.bin / "ssh", r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_SSH_CALLS"
while (( $# > 0 )); do
    case "$1" in
        -o|-p|-i|-F|-l) shift 2 ;;
        -*) shift ;;
        *) break ;;
    esac
done
shift
PATH="/usr/bin:/bin" "$@"
""")
        result = self.run_script(
            SUBMIT, "--run-dir", str(self.run_dir), "--cells", "fast,edge",
            extra_env={"EVO2_SSH": "evo2", "FAKE_SSH_CALLS": str(ssh_calls)},
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("remote pre-flight failed", result.stderr)
        self.assertEqual(self.submitted_argv(), [])
        self.assertFalse((self.run_dir / "manifest.tsv").exists())

    def test_ssh_failure_and_bad_sbatch_responses_fail_closed(self):
        # 1. ssh exits 255 -> fail closed before any cell submits.
        write_executable(self.bin / "ssh", "#!/usr/bin/env bash\necho 'ssh: connect failed' >&2\nexit 255\n")
        ssh_fail = self.run_script(
            SUBMIT, "--run-dir", str(self.run_dir), "--cells", "fast",
            extra_env={"EVO2_SSH": "evo2"},
        )
        self.assertEqual(ssh_fail.returncode, 2)
        self.assertIn("remote pre-flight failed", ssh_fail.stderr)
        self.assertFalse((self.run_dir / "manifest.tsv").exists())

        # 2. sbatch exits 1 -> fail closed.
        bad_sbatch = self.bin / "bad-sbatch"
        write_executable(bad_sbatch, "#!/usr/bin/env bash\necho 'sbatch: error: bad node' >&2\nexit 1\n")
        sbatch_fail = self.run_script(
            SUBMIT, "--run-dir", str(self.run_dir), "--cells", "fast",
            extra_env={"EVO2_SBATCH": str(bad_sbatch)},
        )
        self.assertEqual(sbatch_fail.returncode, 2)
        self.assertIn("sbatch failed for cell 'fast'", sbatch_fail.stderr)
        self.assertFalse((self.run_dir / "manifest.tsv").exists())

        # 3. sbatch returns a non-numeric job id -> fail closed.
        garbage_sbatch = self.bin / "garbage-sbatch"
        write_executable(garbage_sbatch, "#!/usr/bin/env bash\necho 'not-a-job-id'\n")
        bad_id = self.run_script(
            SUBMIT, "--run-dir", str(self.run_dir), "--cells", "fast",
            extra_env={"EVO2_SBATCH": str(garbage_sbatch)},
        )
        self.assertEqual(bad_id.returncode, 2)
        self.assertIn("no parsable job id", bad_id.stderr)
        self.assertFalse((self.run_dir / "manifest.tsv").exists())

    def test_the_table_worker_and_job_prefix_can_come_from_the_environment(self):
        worker = self.tmp / "zen5.sbatch"
        write_executable(
            worker,
            '#!/usr/bin/env bash\nprintf "zen5cell\\tfft\\t1 4\\tcpu/fft\\t5\\n"\n',
        )
        result = self.run_script(
            SUBMIT, "--run-dir", str(self.run_dir), "--dry-run", "--cells", "zen5cell",
            extra_env={
                "EVO2_CELLS": "",
                "EVO2_WORKER": str(worker),
                "EVO2_REMOTE_WORKER": "/cluster/scripts/zen5/run.sbatch",
                "EVO2_JOB_PREFIX": "tenferro-zen5-",
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--job-name=tenferro-zen5-zen5cell", result.stdout)
        self.assertIn("/cluster/scripts/zen5/run.sbatch", result.stdout)
        self.assertIn("--cell zen5cell", result.stdout)
        self.assertEqual(self.submitted_argv(), [])


class WaitCellsTest(FakeClusterTest):
    MANIFEST = "\n".join(
        [
            "# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes",
            "fast\t10001\tperf\t00:15:00\t5",
            "edge\t10002\tperf\t00:30:00\t30",
            "over\t10003\tbench\t00:41:00\t31",
        ]
    ) + "\n"

    def setUp(self):
        super().setUp()
        self.run_dir.mkdir()
        (self.run_dir / "manifest.tsv").write_text(self.MANIFEST, encoding="utf-8")

    def test_all_completed_exits_zero_with_one_line_per_cell(self):
        self.write_states([
            "10001 COMPLETED 0:0 00:12:31",
            "10002 COMPLETED 0:0 00:28:44",
            "10003 COMPLETED 0:0 00:35:10",
        ])
        result = self.run_script(WAIT, str(self.run_dir), "--once")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.strip().splitlines()
        self.assertEqual(
            lines,
            [
                "cell=fast job=10001 state=COMPLETED exit=0:0 elapsed=00:12:31 result=ok",
                "cell=edge job=10002 state=COMPLETED exit=0:0 elapsed=00:28:44 result=ok",
                "cell=over job=10003 state=COMPLETED exit=0:0 elapsed=00:35:10 result=ok",
            ],
        )
        self.assertIn("all 3 cell(s) completed", result.stderr)

    def test_failed_and_timed_out_cells_fail_the_wait(self):
        self.write_states([
            "10001 COMPLETED 0:0 00:12:31",
            "10002 FAILED 2:0 00:04:02",
            "10003 TIMEOUT 0:15 00:30:00",
        ])
        result = self.run_script(WAIT, str(self.run_dir), "--once")
        self.assertEqual(result.returncode, 1)
        lines = result.stdout.strip().splitlines()
        self.assertIn("cell=fast job=10001 state=COMPLETED exit=0:0 elapsed=00:12:31 result=ok", lines)
        self.assertIn("cell=edge job=10002 state=FAILED exit=2:0 elapsed=00:04:02 result=fail", lines)
        self.assertIn("cell=over job=10003 state=TIMEOUT exit=0:15 elapsed=00:30:00 result=fail", lines)
        self.assertIn("2 of 3 cell(s) did not complete", result.stderr)

    def test_cancelled_is_terminal(self):
        self.write_states([
            "10001 COMPLETED 0:0 00:12:31",
            "10002 CANCELLED 0:15 00:01:00",
            "10003 COMPLETED 0:0 00:35:10",
        ])
        result = self.run_script(WAIT, str(self.run_dir), "--once")
        self.assertEqual(result.returncode, 1)
        self.assertIn("state=CANCELLED", result.stdout)
        self.assertIn("result=fail", result.stdout)

    def test_a_state_suffix_plus_is_terminal(self):
        self.write_states([
            "10001 COMPLETED+ 0:0 00:12:31",
            "10002 COMPLETED+ 0:0 00:28:44",
            "10003 COMPLETED+ 0:0 00:35:10",
        ])
        result = self.run_script(WAIT, str(self.run_dir), "--once")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("state=COMPLETED exit=0:0", result.stdout)

    def test_jobcomp_log_fallback_when_job_ages_out_of_scontrol(self):
        # 10001 is in scontrol; 10002 and 10003 were purged from scontrol and
        # must be resolved from EVO2_JOBCOMP_LOG (with and without ExitCode).
        self.write_states([
            "10001 COMPLETED 0:0 00:12:31",
            "10002 PURGED 0:0 00:00:00",
            "10003 PURGED 0:0 00:00:00",
        ])
        self.jobcomp_log.write_text(
            "JobId=10002 UserId=benchuser(60001) Name=tenferro-evo2-edge JobState=COMPLETED "
            "Partition=perf StartTime=2026-12-12T06:00:00 EndTime=2026-12-12T06:15:30\n"
            "JobId=10003 UserId=benchuser(60001) Name=tenferro-evo2-over JobState=FAILED "
            "Partition=bench StartTime=2026-12-12T06:20:00 EndTime=2026-12-12T06:25:05 ExitCode=1:0\n",
            encoding="utf-8",
        )
        result = self.run_script(WAIT, str(self.run_dir), "--once")
        self.assertEqual(result.returncode, 1)
        lines = result.stdout.strip().splitlines()
        self.assertEqual(
            lines,
            [
                "cell=fast job=10001 state=COMPLETED exit=0:0 elapsed=00:12:31 result=ok",
                "cell=edge job=10002 state=COMPLETED exit=0:0 elapsed=00:15:30 result=ok",
                "cell=over job=10003 state=FAILED exit=1:0 elapsed=00:05:05 result=fail",
            ],
        )

    def test_a_job_that_vanishes_from_slurm_fails_after_n_polls(self):
        # 10002 never appears in squeue, scontrol, or jobcomp.log.
        self.write_states([
            "10001 COMPLETED 0:0 00:12:31",
            "10003 COMPLETED 0:0 00:35:10",
        ])
        result = self.run_script(WAIT, str(self.run_dir), "--interval", "0",
                                 extra_env={"EVO2_WAIT_MAX_MISSES": "2"})
        self.assertEqual(result.returncode, 1)
        self.assertIn("cell=edge job=10002 state=MISSING", result.stdout)
        self.assertIn("result=fail", result.stdout)
        self.assertIn("no Slurm record for cell edge", result.stderr)

    def test_polls_squeue_until_active_jobs_finish_in_scontrol(self):
        self.write_states([
            "10001 PENDING 0:0 00:00:00",
            "10001 RUNNING 0:0 00:01:00",
            "10001 COMPLETED 0:0 00:12:31",
            "10002 PENDING 0:0 00:00:00",
            "10002 COMPLETED 0:0 00:28:44",
            "10003 COMPLETED 0:0 00:35:10",
        ])
        result = self.run_script(WAIT, str(self.run_dir), "--interval", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cell=fast job=10001 state=COMPLETED", result.stdout)
        self.assertIn("wait: ", result.stderr)
        squeue_calls = Path(self.env["FAKE_SQUEUE_CALLS"]).read_text(encoding="utf-8").splitlines()
        scontrol_calls = Path(self.env["FAKE_SCONTROL_CALLS"]).read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(squeue_calls), 3, squeue_calls)
        self.assertGreaterEqual(len(scontrol_calls), 3, scontrol_calls)
        for call in squeue_calls:
            self.assertTrue(call.startswith("squeue "), call)
            self.assertIn(" -j ", call)

    def test_once_reports_pending_and_exits_nonzero(self):
        self.write_states([
            "10001 RUNNING 0:0 00:01:00",
            "10002 PENDING 0:0 00:00:00",
            "10003 COMPLETED 0:0 00:35:10",
        ])
        result = self.run_script(WAIT, str(self.run_dir), "--once")
        self.assertEqual(result.returncode, 1)
        self.assertIn("cell=fast job=10001 state=RUNNING exit=? elapsed=? result=pending", result.stdout)
        self.assertIn("cell=edge job=10002 state=PENDING", result.stdout)
        self.assertIn("cell=over job=10003 state=COMPLETED", result.stdout)
        self.assertIn("still not terminal", result.stderr)

    def test_rerun_prints_the_same_table_and_exit_code(self):
        self.write_states([
            "10001 COMPLETED 0:0 00:12:31",
            "10002 FAILED 2:0 00:04:02",
            "10003 COMPLETED 0:0 00:35:10",
        ])
        first = self.run_script(WAIT, str(self.run_dir), "--once")
        second = self.run_script(WAIT, str(self.run_dir), "--once")
        self.assertEqual(first.returncode, 1)
        self.assertEqual(second.returncode, 1)
        self.assertEqual(first.stdout, second.stdout)

    def test_wait_times_out_instead_of_hanging(self):
        self.write_states([
            "10001 PENDING 0:0 00:00:00",
            "10002 PENDING 0:0 00:00:00",
            "10003 PENDING 0:0 00:00:00",
        ])
        result = self.run_script(WAIT, str(self.run_dir), "--interval", "0", "--timeout", "1")
        self.assertEqual(result.returncode, 1)
        self.assertIn("wait timed out", result.stderr)

    def test_missing_manifest_is_a_usage_error(self):
        result = self.run_script(WAIT, str(self.tmp / "nowhere"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("not readable", result.stderr)

    def test_missing_squeue_or_ssh_failure_fails_closed(self):
        # 1. PATH without squeue/scontrol must fail closed (exit 2).
        empty_bin = self.tmp / "empty-bin"
        empty_bin.mkdir()
        write_executable(empty_bin / "hostname", FAKE_HOSTNAME)
        result = self.run_script(WAIT, str(self.run_dir), "--once",
                                 extra_env={"PATH": f"{empty_bin}:/usr/bin:/bin"})
        self.assertEqual(result.returncode, 2)
        self.assertIn("squeue", result.stderr)

        # 2. ssh exit 255 in wait_cells.sh must fail closed (exit 2).
        write_executable(self.bin / "ssh", "#!/usr/bin/env bash\necho 'ssh: lost connection' >&2\nexit 255\n")
        ssh_fail = self.run_script(WAIT, str(self.run_dir), "--once",
                                   extra_env={"EVO2_SSH": "evo2"})
        self.assertEqual(ssh_fail.returncode, 2)
        self.assertIn("pre-flight failed", ssh_fail.stderr)

        # 3. ssh passes pre-flight but fails with 255 during squeue -> fail closed.
        write_executable(self.bin / "ssh", r"""#!/usr/bin/env bash
set -euo pipefail
while (( $# > 0 )); do
    case "$1" in
        -o|-p|-i|-F|-l) shift 2 ;;
        -*) shift ;;
        *) break ;;
    esac
done
shift
if [[ "$1" == "command" || "$1" == "hostname" ]]; then
    "$@"
    exit $?
fi
echo "ssh: connection reset" >&2
exit 255
""")
        mid_fail = self.run_script(WAIT, str(self.run_dir), "--once",
                                   extra_env={"EVO2_SSH": "evo2"})
        self.assertEqual(mid_fail.returncode, 2)
        self.assertIn("squeue failed", mid_fail.stderr)


class AggregateCellsTest(FakeClusterTest):
    def setUp(self):
        super().setUp()
        self.local_repo = self.tmp / "local-repo"
        self.run1 = self.local_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000001"
        self.run2 = self.local_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000002"
        self.run1.mkdir(parents=True)
        self.run2.mkdir(parents=True)
        (self.run1 / "run.yaml").write_text("suite_id: cpu/fft\n", encoding="utf-8")
        (self.run2 / "run.yaml").write_text("suite_id: cpu/fft\n", encoding="utf-8")

        self.run_dir.mkdir()
        (self.run_dir / "manifest.tsv").write_text(
            "# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n"
            "fast\t10001\tperf\t00:15:00\t5\n"
            "edge\t10002\tperf\t00:30:00\t30\n",
            encoding="utf-8",
        )
        (self.run_dir / "cells").mkdir()
        (self.run_dir / "cells/fast.runs").write_text(f"{self.run1}\n", encoding="utf-8")
        (self.run_dir / "cells/edge.runs").write_text(f"{self.run2}\n", encoding="utf-8")
        self.python_log = self.tmp / "python.argv"
        self.fake_python = self.bin / "fake-python"
        write_executable(
            self.fake_python,
            "#!/usr/bin/env bash\nset -euo pipefail\nprintf '%s\\n' \"$@\" > \"$FAKE_PYTHON_LOG\"\n",
        )
        self.env["EVO2_REPO_DIR"] = str(self.local_repo)
        self.env["FAKE_PYTHON_LOG"] = str(self.python_log)
        self.env["EVO2_PYTHON"] = str(self.fake_python)

    def test_publishes_every_cells_runs_in_one_call(self):
        result = self.run_script(AGGREGATE, str(self.run_dir))
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = self.python_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(argv[0], "scripts/publish_suite_runs.py")
        self.assertEqual(
            argv[1:],
            [str(self.run1.resolve()), str(self.run2.resolve())],
        )

    def test_missing_run_list_refuses_unless_partial(self):
        (self.run_dir / "cells/edge.runs").unlink()
        refused = self.run_script(AGGREGATE, str(self.run_dir))
        self.assertEqual(refused.returncode, 2)
        self.assertIn("no run list for: edge", refused.stderr)
        self.assertFalse(self.python_log.exists())

        partial = self.run_script(AGGREGATE, str(self.run_dir), "--allow-partial")
        self.assertEqual(partial.returncode, 0, partial.stderr)
        self.assertIn("publishing without edge", partial.stderr)
        argv = self.python_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(argv[1:], [str(self.run1.resolve())])

    def test_local_mode_enforces_shared_checkout_path(self):
        foreign = self.tmp / "other-checkout/data/results/evo2-zen5-16c/cpu/fft/20260101_000099"
        foreign.mkdir(parents=True)
        (self.run_dir / "cells/fast.runs").write_text(f"{foreign}\n", encoding="utf-8")
        refused = self.run_script(AGGREGATE, str(self.run_dir))
        self.assertEqual(refused.returncode, 2)
        self.assertIn("outside local repo", refused.stderr)
        self.assertIn("EVO2_SSH", refused.stderr)
        self.assertFalse(self.python_log.exists())

    def test_ssh_mode_fetches_remote_run_dirs_into_local_repo_and_publishes(self):
        ssh_calls = self.tmp / "ssh.calls"
        write_executable(self.bin / "ssh", FAKE_SSH)

        remote_repo = self.tmp / "remote-repo"
        remote_run1 = remote_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000011"
        remote_run2 = remote_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000012"
        remote_run1.mkdir(parents=True)
        remote_run2.mkdir(parents=True)
        (remote_run1 / "run.yaml").write_text("from: remote1\n", encoding="utf-8")
        (remote_run2 / "run.yaml").write_text("from: remote2\n", encoding="utf-8")

        remote_run_dir = self.tmp / "remote-rundir"
        (remote_run_dir / "cells").mkdir(parents=True)
        (remote_run_dir / "cells/fast.runs").write_text(f"{remote_run1}\n", encoding="utf-8")
        (remote_run_dir / "cells/edge.runs").write_text(f"{remote_run2}\n", encoding="utf-8")

        # Separate local repo with no fetched runs yet.
        dest_repo = self.tmp / "dest-repo"
        dest_repo.mkdir()
        extra = {
            "EVO2_SSH": "evo2",
            "EVO2_REPO_DIR": str(dest_repo),
            "EVO2_REMOTE_RUN_DIR": str(remote_run_dir),
            "FAKE_SSH_CALLS": str(ssh_calls),
        }
        result = self.run_script(AGGREGATE, str(self.run_dir), extra_env=extra)
        self.assertEqual(result.returncode, 0, result.stderr)

        expected1 = (dest_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000011").resolve()
        expected2 = (dest_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000012").resolve()
        self.assertEqual((expected1 / "run.yaml").read_text(encoding="utf-8"), "from: remote1\n")
        self.assertEqual((expected2 / "run.yaml").read_text(encoding="utf-8"), "from: remote2\n")
        argv = self.python_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(argv, ["scripts/publish_suite_runs.py", str(expected1), str(expected2)])
        calls = ssh_calls.read_text(encoding="utf-8").splitlines()
        self.assertTrue(any("-o BatchMode=yes -o ConnectTimeout=10 evo2" in call for call in calls), calls)

    def test_ssh_mode_refuses_to_overwrite_existing_local_run_and_names_it(self):
        write_executable(self.bin / "ssh", FAKE_SSH)
        remote_repo = self.tmp / "remote-repo"
        remote_run = remote_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000031"
        remote_run.mkdir(parents=True)
        (remote_run / "run.yaml").write_text("from: remote\n", encoding="utf-8")
        remote_run_dir = self.tmp / "remote-rundir"
        (remote_run_dir / "cells").mkdir(parents=True)
        (remote_run_dir / "cells/fast.runs").write_text(f"{remote_run}\n", encoding="utf-8")

        dest_repo = self.tmp / "dest-repo"
        existing = dest_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000031"
        existing.mkdir(parents=True)
        (existing / "run.yaml").write_text("existing: keep\n", encoding="utf-8")
        extra = {
            "EVO2_SSH": "evo2",
            "EVO2_REPO_DIR": str(dest_repo),
            "EVO2_REMOTE_RUN_DIR": str(remote_run_dir),
            "FAKE_SSH_CALLS": str(self.tmp / "ssh.calls"),
        }
        result = self.run_script(AGGREGATE, str(self.run_dir), extra_env=extra)
        self.assertEqual(result.returncode, 2)
        self.assertIn("refusing to overwrite", result.stderr)
        self.assertIn(str(existing), result.stderr)
        self.assertEqual((existing / "run.yaml").read_text(encoding="utf-8"),
                         "existing: keep\n")
        self.assertFalse(self.python_log.exists())

    def test_ssh_retry_after_partial_import_reuses_identical_destination(self):
        write_executable(self.bin / "ssh", FAKE_SSH)
        remote_repo = self.tmp / "remote-repo"
        fast = remote_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000041"
        edge = remote_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000042"
        for run, label in ((fast, "fast"), (edge, "edge")):
            run.mkdir(parents=True)
            (run / "run.yaml").write_text(f"from: {label}\n", encoding="utf-8")
        remote_run_dir = self.tmp / "remote-rundir"
        (remote_run_dir / "cells").mkdir(parents=True)
        (remote_run_dir / "cells/fast.runs").write_text(f"{fast}\n", encoding="utf-8")

        dest_repo = self.tmp / "dest-repo"
        dest_repo.mkdir()
        extra = {
            "EVO2_SSH": "evo2",
            "EVO2_REPO_DIR": str(dest_repo),
            "EVO2_REMOTE_RUN_DIR": str(remote_run_dir),
            "FAKE_SSH_CALLS": str(self.tmp / "ssh.calls"),
        }
        first = self.run_script(AGGREGATE, str(self.run_dir), extra_env=extra)
        self.assertEqual(first.returncode, 2)
        self.assertIn("no run list for: edge", first.stderr)
        local_fast = dest_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000041"
        self.assertEqual((local_fast / "run.yaml").read_text(encoding="utf-8"),
                         "from: fast\n")

        (remote_run_dir / "cells/edge.runs").write_text(f"{edge}\n", encoding="utf-8")
        second = self.run_script(AGGREGATE, str(self.run_dir), extra_env=extra)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        local_edge = dest_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000042"
        self.assertEqual((local_fast / "run.yaml").read_text(encoding="utf-8"),
                         "from: fast\n")
        self.assertEqual((local_edge / "run.yaml").read_text(encoding="utf-8"),
                         "from: edge\n")
        argv = self.python_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(argv[1:], [str(local_fast.resolve()), str(local_edge.resolve())])

    def test_ssh_mode_does_not_let_ssh_consume_manifest_or_run_list_stdin(self):
        # Regression test for #613: real ssh drains stdin unless isolated
        # (`-n` / `</dev/null`). Use a fake ssh that unconditionally consumes
        # stdin so both the outer manifest loop (4 cells) and the inner
        # per-cell runs loop (2 runs in the first cell) fail unless stdin is
        # redirected from /dev/null.
        ssh_calls = self.tmp / "ssh.calls"
        write_executable(self.bin / "ssh", r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_SSH_CALLS"
cat >/dev/null
while (( $# > 0 )); do
    case "$1" in
        -o|-p|-i|-F|-l) shift 2 ;;
        -*) shift ;;
        *) break ;;
    esac
done
host="$1"
shift
"$@"
""")

        (self.run_dir / "manifest.tsv").write_text(
            "# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n"
            "fast\t10001\tperf\t00:15:00\t5\n"
            "edge\t10002\tperf\t00:30:00\t30\n"
            "over\t10003\tbench\t00:41:00\t31\n"
            "long\t10004\tbench\t00:55:00\t45\n",
            encoding="utf-8",
        )

        remote_repo = self.tmp / "remote-repo"
        remote_runs = [
            ("fast1", remote_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000021"),
            ("fast2", remote_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000022"),
            ("edge", remote_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000023"),
            ("over", remote_repo / "data/results/evo2-zen5-16c/cpu/small_work/20260101_000024"),
            ("long", remote_repo / "data/results/evo2-zen5-16c/cpu/small_work/20260101_000025"),
        ]
        for label, run_path in remote_runs:
            run_path.mkdir(parents=True)
            (run_path / "run.yaml").write_text(f"from: {label}\n", encoding="utf-8")

        remote_run_dir = self.tmp / "remote-rundir"
        (remote_run_dir / "cells").mkdir(parents=True)
        (remote_run_dir / "cells/fast.runs").write_text(
            f"{remote_runs[0][1]}\n{remote_runs[1][1]}\n", encoding="utf-8"
        )
        (remote_run_dir / "cells/edge.runs").write_text(f"{remote_runs[2][1]}\n", encoding="utf-8")
        (remote_run_dir / "cells/over.runs").write_text(f"{remote_runs[3][1]}\n", encoding="utf-8")
        (remote_run_dir / "cells/long.runs").write_text(f"{remote_runs[4][1]}\n", encoding="utf-8")

        dest_repo = self.tmp / "dest-repo"
        dest_repo.mkdir()
        extra = {
            "EVO2_SSH": "evo2",
            "EVO2_REPO_DIR": str(dest_repo),
            "EVO2_REMOTE_RUN_DIR": str(remote_run_dir),
            "FAKE_SSH_CALLS": str(ssh_calls),
        }
        result = self.run_script(AGGREGATE, str(self.run_dir), extra_env=extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("aggregate: 5 run director(ies) from 4 cell(s)", result.stderr)

        expected_dirs = []
        for label, run_path in remote_runs:
            rel = run_path.relative_to(remote_repo)
            expected = (dest_repo / rel).resolve()
            self.assertEqual((expected / "run.yaml").read_text(encoding="utf-8"), f"from: {label}\n")
            expected_dirs.append(str(expected))

        argv = self.python_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(argv, ["scripts/publish_suite_runs.py", *expected_dirs])
        calls = ssh_calls.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(calls), 10, calls)  # 1 hostname check + 4 cat cells/*.runs + 5 tar fetches
        for call in calls:
            self.assertIn("-n", call.split(), call)

    def test_latency_external_run_under_work_publishes_but_worker_slot_is_refused(self):
        home = Path(self.env["HOME"])
        (self.run_dir / "manifest.tsv").write_text(
            "# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n"
            "latency\t10003\tperf\t00:30:00\t30\n",
            encoding="utf-8",
        )
        external = home / "work/tenferro-latency/data/results/evo2-zen5-16c/cpu/latency/20260101_000010"
        external.mkdir(parents=True)
        (external / "run.yaml").write_text("suite_id: cpu/latency\n", encoding="utf-8")
        (self.run_dir / "cells/latency.runs").write_text(f"{external}\n", encoding="utf-8")
        accepted = self.run_script(AGGREGATE, str(self.run_dir))
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        argv = self.python_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(argv[1:], [str(external.resolve())])

        worker_run = home / "work/workers/other-slot/data/results/evo2-zen5-16c/cpu/latency/20260101_000011"
        worker_run.mkdir(parents=True)
        (worker_run / "run.yaml").write_text("suite_id: cpu/latency\n", encoding="utf-8")
        (self.run_dir / "cells/latency.runs").write_text(f"{worker_run}\n", encoding="utf-8")
        self.python_log.unlink()
        refused = self.run_script(AGGREGATE, str(self.run_dir))
        self.assertEqual(refused.returncode, 2)
        self.assertIn("worker slot", refused.stderr)
        self.assertFalse(self.python_log.exists())

    def test_latency_external_run_reaches_real_publisher_through_aggregate(self):
        for name in ("scripts", "benchmarks"):
            shutil.copytree(
                ROOT / name,
                self.local_repo / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        shutil.copytree(
            ROOT / "data/instances",
            self.local_repo / "data/instances",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        home = Path(self.env["HOME"])
        external = home / "work/tenferro-latency/data/results/evo2-zen5-16c/cpu/latency/20260101_000010"
        external.mkdir(parents=True)
        records = []
        for backend, per_op in (("tenferro-rs", 1000.0), ("libtorch-cpp", 500.0)):
            for round_index in range(3):
                for n in (10, 100):
                    total = 2000.0 + per_op * n
                    records.append({
                        "case_id": "forward_direct_vs_inference_t1",
                        "arm": "forward_direct_vs_inference",
                        "backend": backend,
                        "threads": 1,
                        "n": n,
                        "round": round_index,
                        "cpu_set": [0],
                        "observer_cpu_set": [8],
                        "observed_cpu_mhz_after": {"0": 4000.0, "8": 3000.0},
                        "samples_ns": [total] * 9,
                        "validation_kind": "single_step_exp",
                    })
        (external / "samples.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
        (external / "run.yaml").write_text(
            "schema_version: 1\n"
            "target_profile: evo2-zen5-16c\n"
            "suite_id: cpu/latency\n"
            "timestamp: '2026-01-01T00:00:00Z'\n"
            "tenferro_rs:\n"
            "  commit: " + "b" * 40 + "\n"
            "  features: [native]\n"
            "environment:\n"
            "  hostname: evo2\n"
            "collection:\n"
            "  libtorch:\n"
            "    version: 2.7.0+cpu\n"
            "    build: cpu\n"
            "    at_set_num_threads: [1]\n"
            "  rounds: 3\n",
            encoding="utf-8",
        )
        (external / "host.yaml").write_text(
            "hostname: evo2\n"
            "cpu_model: AMD Ryzen AI MAX+ 395\n"
            "scaling_governors: [performance]\n"
            "boost: disabled\n",
            encoding="utf-8",
        )
        (self.run_dir / "manifest.tsv").write_text(
            "# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n"
            "latency\t10003\tperf\t00:30:00\t30\n",
            encoding="utf-8",
        )
        (self.run_dir / "cells/latency.runs").write_text(f"{external}\n", encoding="utf-8")
        extra_env = {"EVO2_PYTHON": sys.executable}
        if os.environ.get("PYTHONPATH"):
            extra_env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        result = self.run_script(AGGREGATE, str(self.run_dir), extra_env=extra_env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        page = self.local_repo / "result/evo2-zen5-16c/cpu/latency.md"
        summary = self.local_repo / "result/evo2-zen5-16c/cpu/latency.summary.json"
        self.assertTrue(page.is_file())
        self.assertTrue(summary.is_file())
        document = json.loads(summary.read_text(encoding="utf-8"))
        self.assertEqual(
            document["source_runs"][0]["run"],
            "~/work/tenferro-latency/data/results/evo2-zen5-16c/cpu/latency/20260101_000010",
        )
        self.assertNotIn(str(self.tmp), page.read_text(encoding="utf-8"))
        self.assertNotIn(str(self.tmp), summary.read_text(encoding="utf-8"))
        self.assertIn("## Observed CPU MHz after subprocess", page.read_text(encoding="utf-8"))

    def test_ssh_failure_in_aggregate_fails_closed(self):
        write_executable(self.bin / "ssh", "#!/usr/bin/env bash\necho 'ssh: refused' >&2\nexit 255\n")
        result = self.run_script(AGGREGATE, str(self.run_dir), extra_env={"EVO2_SSH": "evo2"})
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.python_log.exists())


FAKE_GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
}


def make_fake_sysfs(root: Path, *, cpus: int = 4) -> Path:
    sysfs = root / "cpu"
    (sysfs / "cpufreq").mkdir(parents=True)
    (sysfs / "online").write_text(f"0-{cpus - 1}\n", encoding="utf-8")
    (sysfs / "cpufreq" / "boost").write_text("0\n", encoding="utf-8")
    for cpu in range(cpus):
        cpufreq = sysfs / f"cpu{cpu}" / "cpufreq"
        cpufreq.mkdir(parents=True)
        (cpufreq / "scaling_max_freq").write_text("3000000\n", encoding="utf-8")
        (cpufreq / "scaling_governor").write_text("performance\n", encoding="utf-8")
    return sysfs


FAKE_STATUS_WRITE = 'printf \'{"complete": true}\\n\' > "$run_dir/case""_status.json"\n'


class WorkerCellModeTest(FakeClusterTest):
    """Runs the worker inside a fake checkout with fake tools on PATH."""

    def setUp(self):
        super().setUp()
        self.repo = self.tmp / "repo"
        (self.repo / "pins").mkdir(parents=True)
        # The validator scans the checkout it collects in.
        (self.repo / "scripts/evo2").mkdir(parents=True)
        for name in ("run.sbatch", "case_status_producers.py"):
            shutil.copy(EVO2 / name, self.repo / "scripts/evo2" / name)
        shutil.copy(ROOT / "scripts/tenferro_checkout.sh",
                    self.repo / "scripts/tenferro_checkout.sh")
        (self.repo / "data/results/evo2-zen5-16c/cpu").mkdir(parents=True)
        (self.repo / "Cargo.toml").write_text("[package]\nname = \"fake\"\n", encoding="utf-8")
        (self.repo / "pins/tenferro-rs.rev").write_text(
            "0" * 40 + "\n", encoding="utf-8")

        self.runs_log = self.tmp / "runs.log"
        self._write_runner("run_all.sh", "cpu/einsum")
        self._write_runner("run_cpu_fft.sh", "cpu/fft")
        self._write_runner("run_overhead_smoke.sh", "cpu/overhead_smoke")
        self._write_runner("run_small_work.sh", "cpu/small_work")
        self._write_runner("run_cpu_session.sh", "cpu/session_matrix")
        self._write_runner("run_cpu_public_api.sh", "cpu/public_api")
        self._write_runner("run_perf_issues.sh", "cpu/perf_issues")
        self._write_runner("run_cpu_latency.sh", "cpu/latency")
        (self.repo / "scripts/run_cpu_followup.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (self.repo / "scripts/run_cpu_followup.sh").chmod(0o755)
        (self.repo / "scripts/setup_extern_deps.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (self.repo / "scripts/setup_extern_deps.sh").chmod(0o755)
        (self.repo / "scripts/benchmark_host_idle.sh").write_text(
            "assert_benchmark_host_idle() { return 0; }\n", encoding="utf-8")

        # A real git repository for extern/tenferro-rs, so the pin check and the
        # dirty-tree check run against git rather than a stub.
        self.extern = self.repo / "extern/tenferro-rs"
        self.extern.mkdir(parents=True)
        (self.extern / "README.md").write_text("pin\n", encoding="utf-8")
        env = dict(os.environ)
        env.update(FAKE_GIT_IDENTITY)
        subprocess.run(["git", "init", "-q"], cwd=self.extern, env=env, check=True)
        subprocess.run(["git", "add", "README.md"], cwd=self.extern, env=env, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "pin"], cwd=self.extern, env=env, check=True)
        subprocess.run(["git", "init", "-q"], cwd=self.repo, env=env, check=True)
        subprocess.run(["git", "add", "Cargo.toml", "scripts", "pins"], cwd=self.repo, env=env, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "repo"], cwd=self.repo, env=env, check=True)
        self.pinned = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=self.extern, env=env,
            capture_output=True, text=True, check=True).stdout.strip()

        for tool in ("cargo", "uv", "julia"):
            write_executable(
                self.bin / tool,
                f"#!/usr/bin/env bash\nprintf '{tool} %s\\n' \"$*\" >> \"$TOOLS_LOG\"\nexit 0\n",
            )
        self.tools_log = self.tmp / "tools.log"

        self.sysfs = make_fake_sysfs(self.tmp / "sysfs")
        self.cpuinfo = self.tmp / "cpuinfo"
        self.cpuinfo.write_text("model name\t: AMD Ryzen AI MAX+ 395 w/ Radeon 8060S\n",
                                encoding="utf-8")
        self.worker_run_dir = self.tmp / "rundir"
        self.worker_run_dir.mkdir()

        self.env.update({
            "EVO2_REPO_DIR": str(self.repo),
            "EVO2_SYSFS_CPU": str(self.sysfs),
            "EVO2_PROC_CPUINFO": str(self.cpuinfo),
            "EVO2_RUN_DIR": str(self.worker_run_dir),
            "EVO2_BENCH_RAM_ROOT": "",
            "TENFERRO_REF": self.pinned,
            "SLURM_JOB_ID": "4242",
            "SLURM_JOB_PARTITION": "perf",
            "SLURM_JOB_TIME_LIMIT": "00:30:00",
            "SLURM_CPUS_PER_TASK": "16",
            "SLURM_SUBMIT_DIR": str(self.repo),
            "BENCHMARK_RAW_ONLY": "1",
            "PINNED_IDLE_SECONDS": "0",
            "PINNED_RETRIES": "1",
            "PINNED_WAIT": "0",
            "RUNS_LOG": str(self.runs_log),
            "TOOLS_LOG": str(self.tools_log),
        })

    def _write_runner(self, name: str, suite: str) -> None:
        suite_name = suite.split("/", 1)[1]
        body = f"""#!/usr/bin/env bash
set -euo pipefail
printf '%s %s\\n' "{name}" "$*" >> "$RUNS_LOG"
results_root="${{BENCHMARK_RESULTS_ROOT:-$PWD/data/results}}"
run_dir="$results_root/evo2-zen5-16c/{suite}/$(date +%Y%m%d_%H%M%S)_$$"
if [[ "{suite}" == cpu/latency ]]; then run_dir="$BENCH_RUN_DIR"; fi
mkdir -p "$run_dir"
printf 'suite: {suite}\\n' > "$run_dir/run.yaml"
printf '{{}}\\n' > "$run_dir/samples.jsonl"
sleep 0.01
"""
        if suite_name == "einsum":
            body += 'printf \'arm\\n\' > "$run_dir/julia_omeinsum_t1_$(date +%Y%m%d_%H%M%S).log"\n'
        if suite in case_status_suites():
            # The scan sees the fake collector; the runner's own write is
            # spelled so that only running it produces the file.
            collector = f"collect_{suite_name}.py"
            (self.repo / "scripts" / collector).write_text(
                'STATUS = "case_status.json"\n', encoding="utf-8")
            body += f": scripts/{collector}\n" + FAKE_STATUS_WRITE
        path = self.repo / "scripts" / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    def run_worker(self, *args: str, extra_env: dict | None = None):
        env = dict(self.env)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(WORKER), *args],
            env=env,
            capture_output=True,
            text=True,
        )

    def test_cell_runs_only_its_own_runner_and_records_its_runs(self):
        result = self.run_worker("--cell", "overhead_smoke")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.runs_log.read_text(encoding="utf-8").splitlines(),
                         ["run_overhead_smoke.sh "])
        runs = (self.worker_run_dir / "cells/overhead_smoke.runs").read_text(
            encoding="utf-8").splitlines()
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0].startswith(str(self.repo) + "/data/results/evo2-zen5-16c/cpu/overhead_smoke/"))
        self.assertIn("cell: id=overhead_smoke group=overhead_smoke threads=() suites=cpu/overhead_smoke budget=10m", result.stdout)
        self.assertIn("recorded_run:", result.stdout)
        self.assertIn("cell_runs:", result.stdout)
        # BENCHMARK_RAW_ONLY=1: a cell never renders a page from its own runs.
        tools = self.tools_log.read_text(encoding="utf-8")
        self.assertNotIn("publish_suite_runs.py", tools)

    def test_cell_resolves_the_harness_build_pin_by_default(self):
        (self.repo / "pins/tenferro-rs-build.rev").write_text(
            self.pinned + "\n", encoding="utf-8")
        env = dict(self.env)
        env.pop("TENFERRO_REF")
        result = subprocess.run(
            ["bash", str(WORKER), "--cell", "overhead_smoke"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"build: tenferro_ref={self.pinned}", result.stdout)

    def test_cell_switches_off_the_follow_up_suites_of_run_all(self):
        result = self.run_worker("--cell", "einsum-t1", extra_env={"SLURM_JOB_PARTITION": "bench"})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.runs_log.read_text(encoding="utf-8").splitlines(),
                         ["run_all.sh 1"])

    def test_a_cell_refuses_a_partition_its_budget_does_not_fit(self):
        result = self.run_worker("--cell", "public_api")
        self.assertEqual(result.returncode, 2)
        self.assertIn("above the 30-min perf partition limit", result.stderr)
        self.assertFalse(self.runs_log.exists())

    def test_power_state_is_checked_after_the_cell_too(self):
        # Drift after timing must fail the job: the fake sysfs is rewritten by
        # the fake runner through a hook the test controls.
        self._write_runner("run_overhead_smoke.sh", "cpu/overhead_smoke")
        runner = self.repo / "scripts/run_overhead_smoke.sh"
        runner.write_text(
            runner.read_text(encoding="utf-8")
            + 'printf "powersave\\n" > "$EVO2_SYSFS_CPU/cpu0/cpufreq/scaling_governor"\n',
            encoding="utf-8",
        )
        result = self.run_worker("--cell", "overhead_smoke")
        self.assertEqual(result.returncode, 2)
        self.assertIn("scaling_governor", result.stderr)
        self.assertFalse((self.worker_run_dir / "cells/overhead_smoke.runs").exists())

    def test_a_resubmitted_cell_replaces_its_run_list(self):
        cells_dir = self.worker_run_dir / "cells"
        cells_dir.mkdir()
        run_list = cells_dir / "overhead_smoke.runs"
        run_list.write_text("/stale/run\n", encoding="utf-8")
        result = self.run_worker("--cell", "overhead_smoke")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        lines = run_list.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        self.assertNotIn("/stale/run", lines)
        self.assertIn("/cpu/overhead_smoke/", lines[0])

    def test_a_perf_allocation_longer_than_the_ceiling_is_refused(self):
        result = self.run_worker(
            "--cell", "overhead_smoke",
            extra_env={"SLURM_JOB_TIME_LIMIT": "01:00:00"},
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("above the 30-minute ceiling", result.stderr)
        self.assertFalse(self.runs_log.exists())

    def test_a_perf_allocation_without_a_time_limit_fails_closed(self):
        result = self.run_worker(
            "--cell", "overhead_smoke",
            extra_env={"SLURM_JOB_TIME_LIMIT": ""},
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("SLURM_JOB_TIME_LIMIT is unset", result.stderr)

    def test_perf_allocation_falls_back_to_scontrol_time_limit(self):
        write_executable(
            self.bin / "scontrol",
            "#!/usr/bin/env bash\necho 'JobId=4242 JobState=RUNNING TimeLimit=00:20:00'\n",
        )
        ok = self.run_worker(
            "--cell", "overhead_smoke",
            extra_env={"SLURM_JOB_TIME_LIMIT": ""},
        )
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

        write_executable(
            self.bin / "scontrol",
            "#!/usr/bin/env bash\necho 'JobId=4242 JobState=RUNNING TimeLimit=01:00:00'\n",
        )
        too_long = self.run_worker(
            "--cell", "overhead_smoke",
            extra_env={"SLURM_JOB_TIME_LIMIT": ""},
        )
        self.assertEqual(too_long.returncode, 2)
        self.assertIn("above the 30-minute ceiling", too_long.stderr)

    def test_a_cell_is_raw_only_by_default(self):
        result = self.run_worker(
            "--cell", "overhead_smoke", extra_env={"BENCHMARK_RAW_ONLY": ""},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        tools = self.tools_log.read_text(encoding="utf-8")
        self.assertNotIn("publish_suite_runs.py", tools)

    def test_a_cell_can_publish_only_its_own_runs(self):
        result = self.run_worker(
            "--cell", "overhead_smoke", extra_env={"BENCHMARK_RAW_ONLY": "0"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        published = [
            line for line in self.tools_log.read_text(encoding="utf-8").splitlines()
            if "publish_suite_runs.py" in line
        ]
        self.assertEqual(len(published), 1, published)
        self.assertIn("cpu/overhead_smoke/", published[0])
        self.assertNotIn("cpu/fft/", published[0])

    def test_per_cell_thread_rows_match_the_single_job_fallback(self):
        # The fallback is the baseline the docs compare against. Run it and
        # compare each runner's thread arguments with the union of the cells
        # that use that runner; `cpu/fft` must stay at 1T/4T, not gain an 8T row.
        result = self.run_worker(
            extra_env={"SLURM_JOB_PARTITION": "bench", "SLURM_JOB_TIME_LIMIT": "12:00:00"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        fallback = {}
        for line in self.runs_log.read_text(encoding="utf-8").splitlines():
            parts = line.split(" ", 1)
            fallback[parts[0]] = parts[1].strip() if len(parts) > 1 else ""

        runner_of_group = {
            "einsum": "run_all.sh",
            "fft": "run_cpu_fft.sh",
            "small_work": "run_small_work.sh",
            "session_matrix": "run_cpu_session.sh",
            "overhead_smoke": "run_overhead_smoke.sh",
            "public_api": "run_cpu_public_api.sh",
            "perf_issues": "run_perf_issues.sh",
            "latency": "run_cpu_latency.sh",
        }
        cells = {}
        for _cell, group, threads, _suites, _budget in worker_cells():
            runner = runner_of_group[group]
            cells.setdefault(runner, set()).update(threads.split())

        self.assertEqual(set(fallback), set(runner_of_group.values()))
        for runner, args in fallback.items():
            self.assertIn(runner, cells, runner)
            self.assertEqual(cells[runner], set(args.split()), runner)
        self.assertEqual(fallback["run_cpu_fft.sh"], "1 4")

    def test_latency_records_under_work_even_when_ram_staging_is_available(self):
        bench_ram = self.tmp / "bench-ram"
        bench_ram.mkdir()
        result = self.run_worker("--cell", "latency", extra_env={"EVO2_BENCH_RAM_ROOT": str(bench_ram)})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = Path((self.worker_run_dir / "cells/latency.runs").read_text().strip())
        self.assertEqual(run, Path(self.env["HOME"]) / "work/tenferro-latency/data/results/evo2-zen5-16c/cpu/latency/4242")
        self.assertTrue((run / "samples.jsonl").is_file())
        self.assertEqual(list(bench_ram.iterdir()), [])

    def test_cell_stages_raw_output_in_bench_ram_and_keeps_checkout_clean(self):
        bench_ram = self.tmp / "bench-ram"
        bench_ram.mkdir()
        result = self.run_worker(
            "--cell", "overhead_smoke",
            extra_env={"EVO2_BENCH_RAM_ROOT": str(bench_ram), "SLURM_JOB_ID": "9001"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        runs = (self.worker_run_dir / "cells/overhead_smoke.runs").read_text(
            encoding="utf-8").splitlines()
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0].startswith(str(bench_ram) + "/9001."), runs[0])
        self.assertIn("/data/results/evo2-zen5-16c/cpu/overhead_smoke/", runs[0])
        self.assertTrue((Path(runs[0]) / "run.yaml").is_file())
        # The checkout data/results tree is untouched: no symlink or staged files.
        profile_dir = self.repo / "data/results/evo2-zen5-16c"
        self.assertFalse(profile_dir.is_symlink())
        self.assertEqual([p for p in profile_dir.rglob("*") if p.is_file()], [])

    def test_pre_existing_profile_results_do_not_block_cell_staging(self):
        bench_ram = self.tmp / "bench-ram"
        bench_ram.mkdir()
        stale_job_root = bench_ram / "9002"
        stale_job_root.mkdir()
        (stale_job_root / "stale.txt").write_text("stale\n", encoding="utf-8")
        existing = self.repo / "data/results/evo2-zen5-16c/cpu/overhead_smoke/20260101_000000"
        existing.mkdir(parents=True)
        (existing / "run.yaml").write_text("suite: pre-existing\n", encoding="utf-8")

        result = self.run_worker(
            "--cell", "overhead_smoke",
            extra_env={"EVO2_BENCH_RAM_ROOT": str(bench_ram), "SLURM_JOB_ID": "9002"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        runs = (self.worker_run_dir / "cells/overhead_smoke.runs").read_text(
            encoding="utf-8").splitlines()
        self.assertEqual(len(runs), 1)
        self.assertTrue(runs[0].startswith(str(bench_ram) + "/9002."), runs[0])
        self.assertIn("/data/results/evo2-zen5-16c/cpu/overhead_smoke/", runs[0])
        self.assertTrue((Path(runs[0]) / "run.yaml").is_file())
        # The pre-existing results tree and any earlier job root are left
        # untouched; the cell stages into a fresh attempt root.
        self.assertEqual((existing / "run.yaml").read_text(encoding="utf-8"), "suite: pre-existing\n")
        self.assertEqual((stale_job_root / "stale.txt").read_text(encoding="utf-8"), "stale\n")
        self.assertFalse((self.repo / "data/results/evo2-zen5-16c").is_symlink())
        self.assertEqual(
            sorted(p.name for p in (self.repo / "data/results").iterdir()),
            ["evo2-zen5-16c"],
        )

    def test_same_named_cell_run_writes_to_distinct_root_without_overwriting(self):
        bench_ram = self.tmp / "bench-ram"
        bench_ram.mkdir()
        self._write_runner("run_overhead_smoke.sh", "cpu/overhead_smoke")
        runner = self.repo / "scripts/run_overhead_smoke.sh"
        runner.write_text(
            runner.read_text(encoding="utf-8").replace(
                "$(date +%Y%m%d_%H%M%S)_$$", "20260101_000000"),
            encoding="utf-8",
        )
        existing = self.repo / "data/results/evo2-zen5-16c/cpu/overhead_smoke/20260101_000000"
        existing.mkdir(parents=True)
        (existing / "run.yaml").write_text("suite: existing\n", encoding="utf-8")
        (existing / "samples.jsonl").write_text('{"existing": true}\n', encoding="utf-8")

        result = self.run_worker(
            "--cell", "overhead_smoke",
            extra_env={"EVO2_BENCH_RAM_ROOT": str(bench_ram), "SLURM_JOB_ID": "9003"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # The same-named pre-existing run keeps its own files...
        self.assertEqual((existing / "run.yaml").read_text(encoding="utf-8"), "suite: existing\n")
        self.assertEqual((existing / "samples.jsonl").read_text(encoding="utf-8"),
                         '{"existing": true}\n')
        # ...while the cell writes its output into the distinct job-specific root.
        runs = (self.worker_run_dir / "cells/overhead_smoke.runs").read_text(
            encoding="utf-8").splitlines()
        self.assertEqual(len(runs), 1)
        new_run = Path(runs[0])
        self.assertTrue(str(new_run).startswith(str(bench_ram) + "/9003."), new_run)
        self.assertEqual(
            new_run.relative_to(bench_ram).as_posix().split("/", 1)[1],
            "data/results/evo2-zen5-16c/cpu/overhead_smoke/20260101_000000",
        )
        self.assertEqual((new_run / "run.yaml").read_text(encoding="utf-8"),
                         "suite: cpu/overhead_smoke\n")
        self.assertEqual((new_run / "samples.jsonl").read_text(encoding="utf-8"), "{}\n")

    def test_case_status_is_required_only_for_suites_that_write_it(self):
        bench_ram = self.tmp / "bench-ram"
        bench_ram.mkdir()

        producers = case_status_suites()
        cells = {row[0]: (row[3], "perf" if int(row[4]) <= 30 else "bench") for row in worker_cells()}

        # Suites that do not write case_status.json must succeed without it.
        for job_id, (cell, (suite, partition)) in enumerate(cells.items(), 9101):
            if suite in producers:
                continue
            result = self.run_worker(
                "--cell", cell,
                extra_env={
                    "EVO2_BENCH_RAM_ROOT": str(bench_ram),
                    "SLURM_JOB_ID": str(job_id),
                    "SLURM_JOB_PARTITION": partition,
                },
            )
            self.assertEqual(result.returncode, 0, f"{cell}: {result.stdout}{result.stderr}")
            runs = (self.worker_run_dir / f"cells/{cell}.runs").read_text(
                encoding="utf-8").splitlines()
            self.assertEqual(len(runs), 1)
            self.assertFalse((Path(runs[0]) / "case_status.json").exists())

        # Suites that write case_status.json succeed with it and fail closed without it.
        runners = suite_runners()
        for job_id, (cell, (suite, partition)) in enumerate(cells.items(), 9201):
            if suite not in producers:
                continue
            runner_name = runners[suite]
            ok = self.run_worker(
                "--cell", cell,
                extra_env={
                    "EVO2_BENCH_RAM_ROOT": str(bench_ram),
                    "SLURM_JOB_ID": str(job_id),
                    "SLURM_JOB_PARTITION": partition,
                },
            )
            self.assertEqual(ok.returncode, 0, f"{cell}: {ok.stdout}{ok.stderr}")

            runner = self.repo / "scripts" / runner_name
            runner.write_text(
                runner.read_text(encoding="utf-8").replace(
                    FAKE_STATUS_WRITE,
                    "",
                ),
                encoding="utf-8",
            )
            runs_file = self.worker_run_dir / f"cells/{cell}.runs"
            runs_file.unlink()
            missing = self.run_worker(
                "--cell", cell,
                extra_env={
                    "EVO2_BENCH_RAM_ROOT": str(bench_ram),
                    "SLURM_JOB_ID": f"{job_id}b",
                    "SLURM_JOB_PARTITION": partition,
                },
            )
            self.assertEqual(missing.returncode, 2, f"{cell}: {missing.stdout}{missing.stderr}")
            self.assertIn("missing case_status.json", missing.stderr)
            self.assertFalse(runs_file.exists())

    def test_recorded_run_requires_non_empty_run_yaml(self):
        runner = self.repo / "scripts/run_overhead_smoke.sh"
        runner.write_text(
            runner.read_text(encoding="utf-8").replace(
                'printf \'suite: cpu/overhead_smoke\\n\' > "$run_dir/run.yaml"\n',
                "",
            ),
            encoding="utf-8",
        )
        result = self.run_worker("--cell", "overhead_smoke")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("missing run.yaml", result.stderr)
        self.assertFalse((self.worker_run_dir / "cells/overhead_smoke.runs").exists())

    def path_without_julia(self) -> str:
        """A PATH with the shell's coreutils but no julia anywhere on it.

        The worker and the shell need the host's `/usr/bin`/`/bin` tools, so this
        symlinks them into a scratch directory, dropping every `julia*` entry. A
        host-installed julia (GitHub runners install one) is therefore not
        reachable through PATH and the `$HOME/opt/julia-*/bin` fallback is the
        only candidate left.
        """
        filtered = getattr(self, "_filtered_sys", None)
        if filtered is None:
            filtered = self.tmp / "sysbin"
            filtered.mkdir()
            for sys_dir in ("/usr/bin", "/bin"):
                if not os.path.isdir(sys_dir):
                    continue
                for name in os.listdir(sys_dir):
                    if name.startswith("julia"):
                        continue
                    target = filtered / name
                    if not target.exists() and not target.is_symlink():
                        target.symlink_to(Path(sys_dir) / name)
            self._filtered_sys = filtered
        return f"{self.bin}:{filtered}"

    def test_worker_discovers_julia_in_home_opt(self):
        (self.bin / "julia").unlink()
        # `--discover-tools` resolves PATH and $HOME/opt and exits before the
        # checkout build, `uv sync`, or `julia --project=. -e 'import Pkg;
        # Pkg.instantiate()'`: discovery reads the filesystem and never starts
        # julia, so no julia a CI host exposes can compile here.
        opt_julia_bin = self.tmp / "home/opt/julia-1.13.4/bin"
        opt_julia_bin.mkdir(parents=True)
        write_executable(
            opt_julia_bin / "julia",
            '#!/usr/bin/env bash\nprintf \'opt-julia %s\\n\' "$*" >> "$TOOLS_LOG"\nexit 0\n',
        )
        # A second, older tarball install: `sort -V` must pick the newest one.
        older_julia_bin = self.tmp / "home/opt/julia-1.9.4/bin"
        older_julia_bin.mkdir(parents=True)
        write_executable(older_julia_bin / "julia", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_worker("--discover-tools", extra_env={"PATH": self.path_without_julia()})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        lines = result.stdout.splitlines()
        self.assertIn(f"julia_bin={opt_julia_bin}", lines)
        self.assertIn(f"julia={opt_julia_bin / 'julia'}", lines)
        # The fake julia was found, not run: discovery has no side effects.
        self.assertFalse(self.tools_log.exists())

    def test_worker_keeps_a_julia_already_on_path(self):
        # A julia on PATH wins over the $HOME/opt tarball installs.
        opt_julia_bin = self.tmp / "home/opt/julia-1.13.4/bin"
        opt_julia_bin.mkdir(parents=True)
        write_executable(opt_julia_bin / "julia", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_worker("--discover-tools")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"julia_bin={self.bin}", result.stdout.splitlines())
        # Even a julia that PATH does reach is only reported, never executed.
        self.assertFalse(self.tools_log.exists())

    def test_worker_reports_a_missing_julia_without_failing_discovery(self):
        (self.bin / "julia").unlink()
        result = self.run_worker("--discover-tools", extra_env={"PATH": self.path_without_julia()})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["julia_bin=", "julia="])


def _hhmmss(value: str) -> int:
    match = re.fullmatch(r"(\d+):(\d{2}):(\d{2})", value)
    assert match, value
    hours, minutes, seconds = (int(part) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


if __name__ == "__main__":
    unittest.main()
