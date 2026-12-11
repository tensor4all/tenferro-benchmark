"""Contracts and offline checks for the evo2 per-cell Slurm path.

One cell is one Slurm job. These tests run the driver, the wait loop and the
worker against fake ``sbatch``/``sacct`` executables on PATH and temporary
directories: nothing here connects to evo2, submits a job or measures anything.
"""
from __future__ import annotations

from pathlib import Path
import os
import re
import subprocess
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

# `sacct -j IDS -X -n -P -o JobID,State,ExitCode,Elapsed` against a table of
# successive states: line n for a job is what its n-th poll returns.
FAKE_SACCT = r"""#!/usr/bin/env bash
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
[ -n "$ids" ] || { echo "fake sacct: no -j" >&2; exit 2; }
[ -r "$FAKE_SACCT_STATES" ] || { echo "fake sacct: no state table" >&2; exit 1; }
printf 'sacct %s\n' "$*" >> "$FAKE_SACCT_CALLS"
mkdir -p "$FAKE_SACCT_COUNTER"
IFS=',' read -r -a wanted <<< "$ids"
for job in "${wanted[@]}"; do
    mapfile -t lines < <(awk -v job="$job" '$1 == job' "$FAKE_SACCT_STATES")
    (( ${#lines[@]} > 0 )) || continue
    counter_file="$FAKE_SACCT_COUNTER/$job"
    index=0
    [[ -r "$counter_file" ]] && index="$(cat "$counter_file")"
    last=$(( ${#lines[@]} - 1 ))
    (( index <= last )) || index="$last"
    line="${lines[$index]}"
    read -r _job state exit_code elapsed <<< "$line"
    next=$(( index + 1 ))
    (( next <= last )) || next="$last"
    echo "$next" > "$counter_file"
    printf '%s|%s|%s|%s\n' "$job" "$state" "$exit_code" "$elapsed"
done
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
        # 16T needs SMT off; the weekly set is the 1T/4T/8T rows.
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
    """A temporary PATH with fake sbatch/sacct and a scratch run directory."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        write_executable(self.bin / "sbatch", FAKE_SBATCH)
        write_executable(self.bin / "sacct", FAKE_SACCT)
        (self.tmp / "home").mkdir()
        self.env = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": str(self.tmp / "home"),
            "FAKE_SBATCH_COUNTER": str(self.tmp / "sbatch.counter"),
            "FAKE_SBATCH_DIR": str(self.tmp / "sbatch"),
            "FAKE_SACCT_STATES": str(self.tmp / "sacct.states"),
            "FAKE_SACCT_CALLS": str(self.tmp / "sacct.calls"),
            "FAKE_SACCT_COUNTER": str(self.tmp / "sacct.counter"),
            # The cold-build allowance is exercised by its own test; keep the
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
        Path(self.env["FAKE_SACCT_STATES"]).write_text("\n".join(lines) + "\n", encoding="utf-8")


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
            self.assertIn("--cpus-per-task=32", argv)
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
        self.assertEqual(rows[-1][0], "perf_issues")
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

    def test_the_driver_can_send_sbatch_and_sacct_over_ssh(self):
        ssh_calls = self.tmp / "ssh.calls"
        write_executable(self.bin / "ssh", r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_SSH_CALLS"
host="$1"
shift
exec "$@"
""")
        extra = {"EVO2_SSH": "evo2", "FAKE_SSH_CALLS": str(ssh_calls)}
        result = self.run_script(SUBMIT, "--run-dir", str(self.run_dir),
                                 "--cells", "fast", extra_env=extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.manifest_rows()[0][:2], ["fast", "10001"])
        calls = ssh_calls.read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(call.startswith("evo2 sbatch --parsable") for call in calls), calls)

        self.write_states(["10001 COMPLETED 0:0 00:12:31"])
        result = self.run_script(WAIT, str(self.run_dir), "--once", extra_env=extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = ssh_calls.read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(call.startswith("evo2 sacct -j 10001") for call in calls), calls)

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

    def test_cancelled_by_someone_is_terminal(self):
        self.write_states([
            "10001 COMPLETED 0:0 00:12:31",
            "10002 CANCELLED by 4242 0:15 00:01:00",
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

    def test_a_job_that_vanishes_from_sacct_fails_after_n_polls(self):
        # 10002 never gets a row: polling forever would hang the wait.
        self.write_states([
            "10001 COMPLETED 0:0 00:12:31",
            "10003 COMPLETED 0:0 00:35:10",
        ])
        result = self.run_script(WAIT, str(self.run_dir), "--interval", "0",
                                 extra_env={"EVO2_WAIT_MAX_MISSES": "2"})
        self.assertEqual(result.returncode, 1)
        self.assertIn("cell=edge job=10002 state=MISSING", result.stdout)
        self.assertIn("result=fail", result.stdout)
        self.assertIn("no row for cell edge", result.stderr)

    def test_polls_until_every_cell_is_terminal(self):
        self.write_states([
            "10001 PENDING 0:0 00:00:00",
            "10001 RUNNING 0:0 00:00:00",
            "10001 COMPLETED 0:0 00:12:31",
            "10002 PENDING 0:0 00:00:00",
            "10002 COMPLETED 0:0 00:28:44",
            "10003 COMPLETED 0:0 00:35:10",
        ])
        result = self.run_script(WAIT, str(self.run_dir), "--interval", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("cell=fast job=10001 state=COMPLETED", result.stdout)
        self.assertIn("wait: ", result.stderr)
        calls = Path(self.env["FAKE_SACCT_CALLS"]).read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(calls), 3, calls)
        for call in calls:
            self.assertTrue(call.startswith("sacct "), call)
            self.assertIn(" -j ", call)

    def test_once_reports_pending_and_exits_nonzero(self):
        self.write_states([
            "10001 RUNNING 0:0 00:00:00",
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

    def test_unreadable_sacct_fails_closed(self):
        # A PATH without sacct must not be read as "no news is good news".
        empty_bin = self.tmp / "empty-bin"
        empty_bin.mkdir()
        result = self.run_script(WAIT, str(self.run_dir), "--once",
                                 extra_env={"PATH": f"{empty_bin}:/usr/bin:/bin"})
        self.assertEqual(result.returncode, 2)
        self.assertIn("sacct", result.stderr)


class AggregateCellsTest(FakeClusterTest):
    def setUp(self):
        super().setUp()
        self.run_dir.mkdir()
        (self.run_dir / "manifest.tsv").write_text(
            "# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n"
            "fast\t10001\tperf\t00:15:00\t5\n"
            "edge\t10002\tperf\t00:30:00\t30\n",
            encoding="utf-8",
        )
        (self.run_dir / "cells").mkdir()
        (self.run_dir / "cells/fast.runs").write_text(
            "/repo/data/results/evo2-zen5-16c/cpu/fft/20260101_000001\n", encoding="utf-8")
        (self.run_dir / "cells/edge.runs").write_text(
            "/repo/data/results/evo2-zen5-16c/cpu/fft/20260101_000002\n", encoding="utf-8")
        self.python_log = self.tmp / "python.argv"
        self.fake_python = self.bin / "fake-python"
        write_executable(
            self.fake_python,
            "#!/usr/bin/env bash\nset -euo pipefail\nprintf '%s\\n' \"$@\" > \"$FAKE_PYTHON_LOG\"\n",
        )
        self.env["FAKE_PYTHON_LOG"] = str(self.python_log)
        self.env["EVO2_PYTHON"] = str(self.fake_python)

    def test_publishes_every_cells_runs_in_one_call(self):
        result = self.run_script(AGGREGATE, str(self.run_dir))
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = self.python_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(argv[0], "scripts/publish_suite_runs.py")
        self.assertEqual(
            argv[1:],
            [
                "/repo/data/results/evo2-zen5-16c/cpu/fft/20260101_000001",
                "/repo/data/results/evo2-zen5-16c/cpu/fft/20260101_000002",
            ],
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
        self.assertEqual(argv[1:], ["/repo/data/results/evo2-zen5-16c/cpu/fft/20260101_000001"])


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


class WorkerCellModeTest(FakeClusterTest):
    """Runs the worker inside a fake checkout with fake tools on PATH."""

    def setUp(self):
        super().setUp()
        self.repo = self.tmp / "repo"
        (self.repo / "pins").mkdir(parents=True)
        (self.repo / "scripts").mkdir()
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
        pinned = subprocess.run(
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
            "TENFERRO_REF": pinned,
            "SLURM_JOB_ID": "4242",
            "SLURM_JOB_PARTITION": "perf",
            "SLURM_JOB_TIME_LIMIT": "00:30:00",
            "SLURM_CPUS_PER_TASK": "32",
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
run_dir="$PWD/data/results/evo2-zen5-16c/{suite}/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run_dir"
printf 'suite: {suite}\\n' > "$run_dir/run.yaml"
sleep 0.01
"""
        if suite_name == "einsum":
            body += 'printf \'arm\\n\' > "$run_dir/julia_omeinsum_t1_$(date +%Y%m%d_%H%M%S).log"\n'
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


def _hhmmss(value: str) -> int:
    match = re.fullmatch(r"(\d+):(\d{2}):(\d{2})", value)
    assert match, value
    hours, minutes, seconds = (int(part) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


if __name__ == "__main__":
    unittest.main()
