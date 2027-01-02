"""Tests for bench host table adoption, default evo2 identity, and cross-host refusal.

Exercises:
1. Default (evo2) generated sbatch argv and dry-run output match the recorded
   pre-host-table output character for character.
2. A made-up second host in a host table drives --host, --ssh-route, work_root,
   and remote hostname verification across submit_cells.sh, submit_perf_cells.sh,
   wait_cells.sh, aggregate_cells.sh, and benchmark_layout.py, while the weekly
   job prefix stays tenferro-evo2-.
3. Before/after comparisons across different hosts are refused by both
   scripts/detect_regressions.py and campaign_toolkit.compare_runs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[3]
EVO2 = ROOT / "scripts/evo2"
SUBMIT_CELLS = EVO2 / "submit_cells.sh"
SUBMIT_PERF = EVO2 / "submit_perf_cells.sh"
WAIT_CELLS = EVO2 / "wait_cells.sh"
AGGREGATE_CELLS = EVO2 / "aggregate_cells.sh"
BENCH_HOST = EVO2 / "bench_host.py"
DETECTOR = ROOT / "scripts/detect_regressions.py"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(EVO2))

import benchmark_layout  # noqa: E402
import bench_host  # noqa: E402
from campaign_toolkit import compare_runs, descriptor, hosts  # noqa: E402


SECOND_HOST_TABLE = """\
schema_version: 1
default: evo2
hosts:
  evo2:
    ssh_route: evo2
    ssh_route_env: EVO2_SSH
    hostname: EVO-X2
    hardware_profile: evo2-zen5-16c-smt-off
    work_root: $HOME/work
    notes: First bench host.
  evo3:
    ssh_route: evo3
    ssh_route_env: EVO3_SSH
    hostname: EVO-X3
    hardware_profile: evo2-zen5-16c-smt-off
    work_root: $HOME/bench-work
    notes: Made-up second bench host for tests.
"""

FAKE_SBATCH = r"""#!/usr/bin/env bash
set -euo pipefail
n=$(cat "$FAKE_SBATCH_COUNTER" 2>/dev/null || echo 0)
n=$((n + 1))
echo "$n" > "$FAKE_SBATCH_COUNTER"
mkdir -p "$FAKE_SBATCH_DIR"
printf '%s\n' "$@" > "$FAKE_SBATCH_DIR/$n.argv"
echo "2000$n;fakecluster"
"""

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
if (( $# == 1 )) && [[ "$1" == *" "* ]]; then
    bash -c "$1"
else
    "$@"
fi
"""

FAKE_HOSTNAME = r"""#!/usr/bin/env bash
printf '%s\n' "${FAKE_HOSTNAME:-EVO-X2}"
"""

FAKE_SQUEUE = r"""#!/usr/bin/env bash
set -euo pipefail
echo "slurm_load_jobs error: Invalid job id specified" >&2
exit 1
"""

FAKE_SCONTROL = r"""#!/usr/bin/env bash
set -euo pipefail
jid="${@: -1}"
printf 'JobId=%s JobName=tenferro-evo2-fft JobState=COMPLETED ExitCode=0:0 RunTime=00:05:00\n' "$jid"
"""


def write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


class DefaultEvo2IdentityTest(unittest.TestCase):
    """Proves default (evo2) generated job commands and sbatch argv are unchanged."""

    def test_submit_cells_dry_run_matches_recorded_pre_host_table_output(self):
        home = "/home/benchuser"
        run_dir = f"{home}/run"
        repo = str(ROOT)
        base_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": home,
            "EVO2_BUILD_ALLOWANCE_MINUTES": "0",
            "BENCH_TOOLKIT_PYTHON": sys.executable,
        }

        # Recorded pre-host-table output (captured before adopting campaign_toolkit.hosts).
        expected_local = (
            f"dry_run: sbatch --parsable --partition=perf --nodes=1 --ntasks=1 "
            f"--cpus-per-task=16 --mem=29000M --exclusive --time=00:30:00 "
            f"--job-name=tenferro-evo2-fft --chdir={repo} "
            f"--output={run_dir}/logs/fft.%j.log "
            f"--export=ALL\\,BENCHMARK_RAW_ONLY=1\\,EVO2_RUN_DIR={run_dir}\\,EVO2_REPO_DIR={repo} "
            f"{repo}/scripts/evo2/run.sbatch --cell fft\n"
            f"dry_run: sbatch --parsable --partition=perf --nodes=1 --ntasks=1 "
            f"--cpus-per-task=16 --mem=29000M --exclusive --time=00:20:00 "
            f"--job-name=tenferro-evo2-overhead_smoke --chdir={repo} "
            f"--output={run_dir}/logs/overhead_smoke.%j.log "
            f"--export=ALL\\,BENCHMARK_RAW_ONLY=1\\,EVO2_RUN_DIR={run_dir}\\,EVO2_REPO_DIR={repo} "
            f"{repo}/scripts/evo2/run.sbatch --cell overhead_smoke\n"
            "dry_run: 2 cell(s); nothing submitted\n"
        )
        local_res = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--run-dir", run_dir, "--cells", "fft,overhead_smoke", "--dry-run"],
            env={**base_env, "EVO2_SSH": ""},
            capture_output=True,
            text=True,
        )
        self.assertEqual(local_res.returncode, 0, local_res.stderr)
        self.assertEqual(local_res.stdout, expected_local)

        explicit_local = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--local", "--run-dir", run_dir,
             "--cells", "fft,overhead_smoke", "--dry-run"],
            env=base_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(explicit_local.returncode, 0, explicit_local.stderr)
        self.assertEqual(explicit_local.stdout, expected_local)

        expected_ssh = expected_local.replace(
            "dry_run: sbatch ",
            "dry_run: ssh -o BatchMode=yes -o ConnectTimeout=10 evo2 sbatch ",
        )
        # Default host resolution when EVO2_SSH is unset runs over SSH to evo2.
        default_res = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--run-dir", run_dir, "--cells", "fft,overhead_smoke", "--dry-run"],
            env=base_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(default_res.returncode, 0, default_res.stderr)
        self.assertEqual(default_res.stdout, expected_ssh)

        ssh_env = {**base_env, "EVO2_SSH": "evo2"}
        ssh_res = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--run-dir", run_dir, "--cells", "fft,overhead_smoke", "--dry-run"],
            env=ssh_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(ssh_res.returncode, 0, ssh_res.stderr)
        self.assertEqual(ssh_res.stdout, expected_ssh)

        # Selecting the default host explicitly via --host evo2 produces the exact same text.
        host_res = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--host", "evo2", "--run-dir", run_dir, "--cells", "fft,overhead_smoke", "--dry-run"],
            env=base_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(host_res.returncode, 0, host_res.stderr)
        self.assertEqual(host_res.stdout, expected_ssh)

    def test_submit_perf_cells_dry_run_matches_recorded_pre_host_table_output(self):
        home = "/home/benchuser"
        repo = str(ROOT)
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": home,
            "BENCH_TOOLKIT_PYTHON": sys.executable,
        }
        # Recorded pre-host-table output for submit_perf_cells.sh --dry-run.
        expected = (
            f"sbatch --parsable --exclusive --partition=perf --nodes=1 --ntasks=1 "
            f"--cpus-per-task=16 --mem=29000M --time=00:30:00 --chdir={repo} "
            f"--export=ALL,EVO2_PERF_ROOT={home}/work/p147-3148,EVO2_REPO_DIR={repo} "
            f"{repo}/scripts/evo2/perf_attribution.sbatch --cell compute_t1\n"
            f"sbatch --parsable --exclusive --partition=perf --nodes=1 --ntasks=1 "
            f"--cpus-per-task=16 --mem=29000M --time=00:30:00 --chdir={repo} "
            f"--export=ALL,EVO2_PERF_ROOT={home}/work/p147-3148,EVO2_REPO_DIR={repo} "
            f"{repo}/scripts/evo2/perf_attribution.sbatch --cell untracked_t8\n"
        )
        default_res = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--cells", "compute_t1,untracked_t8", "--dry-run"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(default_res.returncode, 0, default_res.stderr)
        self.assertEqual(default_res.stdout, expected)

        host_res = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--host", "evo2", "--cells", "compute_t1,untracked_t8", "--dry-run"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(host_res.returncode, 0, host_res.stderr)
        self.assertEqual(host_res.stdout, expected)

    def test_submit_cells_default_evo2_sbatch_argv_is_exact(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            write_executable(bin_dir / "sbatch", FAKE_SBATCH)
            write_executable(bin_dir / "ssh", FAKE_SSH)
            write_executable(bin_dir / "hostname", FAKE_HOSTNAME)
            run_dir = tmp / "run"
            sbatch_dir = tmp / "sbatch"
            ssh_calls = tmp / "ssh.calls"
            env = {
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "HOME": str(tmp / "home"),
                "EVO2_BUILD_ALLOWANCE_MINUTES": "0",
                "FAKE_SBATCH_COUNTER": str(tmp / "counter"),
                "FAKE_SBATCH_DIR": str(sbatch_dir),
                "FAKE_SSH_CALLS": str(ssh_calls),
                "FAKE_HOSTNAME": "EVO-X2",
                "BENCH_TOOLKIT_PYTHON": sys.executable,
            }
            res = subprocess.run(
                ["bash", str(SUBMIT_CELLS), "--host", "evo2", "--run-dir", str(run_dir), "--cells", "fft"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            argv = (sbatch_dir / "1.argv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                argv,
                [
                    "--parsable",
                    "--partition=perf",
                    "--nodes=1",
                    "--ntasks=1",
                    "--cpus-per-task=16",
                    "--mem=29000M",
                    "--exclusive",
                    "--time=00:30:00",
                    "--job-name=tenferro-evo2-fft",
                    f"--chdir={ROOT}",
                    f"--output={run_dir}/logs/fft.%j.log",
                    f"--export=ALL,BENCHMARK_RAW_ONLY=1,EVO2_RUN_DIR={run_dir},EVO2_REPO_DIR={ROOT}",
                    f"{ROOT}/scripts/evo2/run.sbatch",
                    "--cell",
                    "fft",
                ],
            )


class SecondHostTableTest(unittest.TestCase):
    """Tests host-table routing, work_root, hostname checks, and weekly job invariance."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.hosts_file = self.tmp / "hosts.yaml"
        self.hosts_file.write_text(SECOND_HOST_TABLE, encoding="utf-8")
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        write_executable(self.bin / "sbatch", FAKE_SBATCH)
        write_executable(self.bin / "ssh", FAKE_SSH)
        write_executable(self.bin / "hostname", FAKE_HOSTNAME)
        write_executable(self.bin / "squeue", FAKE_SQUEUE)
        write_executable(self.bin / "scontrol", FAKE_SCONTROL)
        self.base_env = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": str(self.home),
            "BENCH_HOSTS_FILE": str(self.hosts_file),
            "BENCH_TOOLKIT_PYTHON": sys.executable,
            "EVO2_BUILD_ALLOWANCE_MINUTES": "0",
            "FAKE_SBATCH_COUNTER": str(self.tmp / "counter"),
            "FAKE_SBATCH_DIR": str(self.tmp / "sbatch"),
            "FAKE_SSH_CALLS": str(self.tmp / "ssh.calls"),
        }

    def tearDown(self):
        self._tmp.cleanup()

    def test_bench_host_resolution_and_route_precedence(self):
        default_info = bench_host.resolve_host_config(hosts_file=self.hosts_file, env={"HOME": "/h"})
        self.assertEqual(default_info["name"], "evo2")
        self.assertEqual(default_info["ssh_route"], "evo2")
        self.assertEqual(default_info["hostname"], "EVO-X2")
        self.assertEqual(default_info["work_root"], "$HOME/work")
        self.assertEqual(default_info["work_root_expanded"], "/h/work")

        second = bench_host.resolve_host_config(
            host_name="evo3", hosts_file=self.hosts_file, env={"HOME": "/h"}
        )
        self.assertEqual(second["name"], "evo3")
        self.assertEqual(second["ssh_route"], "evo3")
        self.assertEqual(second["hostname"], "EVO-X3")
        self.assertEqual(second["work_root"], "$HOME/bench-work")
        self.assertEqual(second["work_root_expanded"], "/h/bench-work")

        # ssh_route_env overrides table alias; explicit --ssh-route overrides both.
        via_env = bench_host.resolve_host_config(
            host_name="evo3", hosts_file=self.hosts_file, env={"HOME": "/h", "EVO3_SSH": "evo3_vpn"}
        )
        self.assertEqual(via_env["ssh_route"], "evo3_vpn")
        via_cli = bench_host.resolve_host_config(
            host_name="evo3",
            ssh_route="evo3_direct",
            hosts_file=self.hosts_file,
            env={"HOME": "/h", "EVO3_SSH": "evo3_vpn"},
        )
        self.assertEqual(via_cli["ssh_route"], "evo3_direct")
        self.assertEqual(via_cli["hostname"], "EVO-X3")

        with self.assertRaisesRegex(hosts.HostError, "unknown bench host 'nope'.*--ssh-route"):
            bench_host.resolve_host_config(host_name="nope", hosts_file=self.hosts_file, env={"HOME": "/h"})

        # A route-only override that cannot be mapped to a table entry must require --host.
        with self.assertRaisesRegex(hosts.HostError, "unknown_alias.*--host"):
            bench_host.resolve_host_config(
                ssh_route="unknown_alias", hosts_file=self.hosts_file, env={"HOME": "/h"}
            )

        # Explicit --host plus a custom route keeps the host identity and work_root.
        custom_with_host = bench_host.resolve_host_config(
            host_name="evo3",
            ssh_route="unknown_alias",
            hosts_file=self.hosts_file,
            env={"HOME": "/h"},
        )
        self.assertEqual(custom_with_host["name"], "evo3")
        self.assertEqual(custom_with_host["ssh_route"], "unknown_alias")
        self.assertEqual(custom_with_host["hostname"], "EVO-X3")
        self.assertEqual(custom_with_host["work_root"], "$HOME/bench-work")

        # A table entry's static route beats another host's ssh_route_env (e.g. EVO2_SSH=evo3).
        via_evo2_env_to_evo3 = bench_host.resolve_host_config(
            ssh_route="evo3",
            hosts_file=self.hosts_file,
            env={"HOME": "/h", "EVO2_SSH": "evo3"},
        )
        self.assertEqual(via_evo2_env_to_evo3["name"], "evo3")
        self.assertEqual(via_evo2_env_to_evo3["hostname"], "EVO-X3")
        self.assertEqual(via_evo2_env_to_evo3["work_root"], "$HOME/bench-work")

    def test_evo2_ssh_unregistered_alias_resolves_to_evo2_and_checks_evo_x2(self):
        env = {"HOME": "/h", "EVO2_SSH": "unknown_alias"}
        # The driver passes EVO2_SSH as --ssh-route; an unregistered alias
        # still resolves to evo2 because it is evo2's route override.
        info = bench_host.resolve_host_config(
            ssh_route="unknown_alias", hosts_file=self.hosts_file, env=env
        )
        self.assertEqual(info["name"], "evo2")
        self.assertEqual(info["ssh_route"], "unknown_alias")
        self.assertEqual(info["hostname"], "EVO-X2")
        self.assertEqual(info["work_root"], "$HOME/work")
        default_info = bench_host.resolve_host_config(hosts_file=self.hosts_file, env=env)
        self.assertEqual(default_info["name"], "evo2")
        self.assertEqual(default_info["ssh_route"], "unknown_alias")

        run_dir = self.tmp / "run-unknown-alias"
        bad = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--run-dir", str(run_dir), "--cells", "fft"],
            env={**self.base_env, "EVO2_SSH": "unknown_alias", "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad.returncode, 2, bad.stdout + bad.stderr)
        self.assertIn("hostname mismatch", bad.stderr)
        self.assertIn("EVO-X2", bad.stderr)
        self.assertFalse((self.tmp / "sbatch").exists())

        ok = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--run-dir", str(run_dir), "--cells", "fft"],
            env={**self.base_env, "EVO2_SSH": "unknown_alias", "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" unknown_alias command -v sbatch" in c for c in calls), calls)
        self.assertTrue(any(" unknown_alias sbatch --parsable " in c for c in calls), calls)

    def test_submit_cells_second_host_uses_route_work_root_checks_hostname_and_keeps_weekly_job_name(self):
        run_dir = self.tmp / "run-evo3"
        # Wrong remote hostname is refused before sbatch runs.
        bad = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--host", "evo3", "--run-dir", str(run_dir), "--cells", "fft"],
            env={**self.base_env, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad.returncode, 2)
        self.assertIn("hostname mismatch", bad.stderr)
        self.assertFalse((self.tmp / "sbatch").exists())

        # Matching remote hostname succeeds on evo3 route and propagates work_root.
        ok = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--host", "evo3", "--run-dir", str(run_dir), "--cells", "fft"],
            env={**self.base_env, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo3 sbatch --parsable " in c for c in calls), calls)
        argv = (self.tmp / "sbatch/1.argv").read_text(encoding="utf-8").splitlines()
        # Weekly job name stays tenferro-evo2- even when targeting another host.
        self.assertIn("--job-name=tenferro-evo2-fft", argv)
        self.assertIn(
            f"--export=ALL,BENCHMARK_RAW_ONLY=1,EVO2_RUN_DIR={run_dir},EVO2_REPO_DIR={ROOT},BENCH_WORK_ROOT=$HOME/bench-work",
            argv,
        )

    def test_submit_perf_cells_second_host_uses_route_work_root_and_checks_hostname(self):
        dry = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--host", "evo3", "--cells", "compute_t1", "--dry-run"],
            env=self.base_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn(f"EVO2_PERF_ROOT={self.home}/bench-work/p147-3148", dry.stdout)

        bad = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--host", "evo3", "--cells", "compute_t1"],
            env={**self.base_env, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad.returncode, 2)
        self.assertIn("hostname mismatch", bad.stderr)
        self.assertFalse((self.tmp / "sbatch").exists())

        ok = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--host", "evo3", "--cells", "compute_t1"],
            env={**self.base_env, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo3 " in c and "sbatch --parsable" in c for c in calls), calls)
        self.assertTrue((self.home / "bench-work/p147-3148/submitted.tsv").is_file())

    def test_submit_perf_cells_evo2_ssh_second_host_resolves_work_root_and_hostname(self):
        env_evo3 = {**self.base_env, "EVO2_SSH": "evo3"}
        dry = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--cells", "compute_t1", "--dry-run"],
            env=env_evo3,
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn(f"EVO2_PERF_ROOT={self.home}/bench-work/p147-3148", dry.stdout)

        bad = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--cells", "compute_t1"],
            env={**env_evo3, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad.returncode, 2)
        self.assertIn("hostname mismatch", bad.stderr)
        self.assertFalse((self.tmp / "sbatch").exists())

        ok = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--cells", "compute_t1"],
            env={**env_evo3, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo3 " in c and "sbatch --parsable" in c for c in calls), calls)
        self.assertTrue((self.home / "bench-work/p147-3148/submitted.tsv").is_file())

    def test_unmapped_ssh_route_requires_host_and_explicit_host_plus_custom_route_verifies_hostname(self):
        run_dir = self.tmp / "run-route"
        run_dir.mkdir()
        (run_dir / "manifest.tsv").write_text(
            "# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n"
            "fft\t20001\tperf\t00:30:00\t15\n",
            encoding="utf-8",
        )
        for cmd in (
            ["bash", str(SUBMIT_CELLS), "--ssh-route", "unknown_alias", "--run-dir", str(run_dir), "--cells", "fft"],
            ["bash", str(SUBMIT_PERF), "--ssh-route", "unknown_alias", "--cells", "compute_t1"],
            ["bash", str(WAIT_CELLS), "--ssh-route", "unknown_alias", "--once", str(run_dir)],
            ["bash", str(AGGREGATE_CELLS), "--ssh-route", "unknown_alias", str(run_dir)],
        ):
            res = subprocess.run(cmd, env=self.base_env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 2, (cmd, res.stdout, res.stderr))
            self.assertIn("--host", res.stderr, (cmd, res.stderr))
        self.assertFalse((self.tmp / "ssh.calls").exists())
        self.assertFalse((self.tmp / "sbatch").exists())

        # Explicit --host with a custom --ssh-route still enforces hostname verification.
        bad_cells = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--host", "evo3", "--ssh-route", "custom_evo3_alias",
             "--run-dir", str(self.tmp / "run-custom"), "--cells", "fft"],
            env={**self.base_env, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad_cells.returncode, 2)
        self.assertIn("hostname mismatch", bad_cells.stderr)
        self.assertFalse((self.tmp / "sbatch").exists())

        ok_cells = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--host", "evo3", "--ssh-route", "custom_evo3_alias",
             "--run-dir", str(self.tmp / "run-custom"), "--cells", "fft"],
            env={**self.base_env, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok_cells.returncode, 0, ok_cells.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" custom_evo3_alias sbatch --parsable " in c for c in calls), calls)

        bad_perf = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--host", "evo3", "--ssh-route", "custom_evo3_alias",
             "--cells", "compute_t1"],
            env={**self.base_env, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad_perf.returncode, 2)
        self.assertIn("hostname mismatch", bad_perf.stderr)

        ok_perf = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--host", "evo3", "--ssh-route", "custom_evo3_alias",
             "--cells", "compute_t1"],
            env={**self.base_env, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok_perf.returncode, 0, ok_perf.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" custom_evo3_alias " in c and "sbatch --parsable" in c for c in calls), calls)

    def test_submit_and_wait_cells_default_to_table_host_and_local_modes(self):
        write_executable(self.bin / "squeue", FAKE_SQUEUE)
        write_executable(self.bin / "scontrol", FAKE_SCONTROL)
        fake_python = self.bin / "fake-python"
        write_executable(
            fake_python,
            "#!/usr/bin/env bash\nset -euo pipefail\nprintf '%s\\n' \"$@\" > \"$FAKE_PYTHON_LOG\"\n",
        )
        python_log = self.tmp / "python.argv"
        env = {**self.base_env, "FAKE_HOSTNAME": "EVO-X2"}

        # EVO2_SSH unset: resolve default evo2 from the table and use SSH.
        run_dir = self.tmp / "run-default-host"
        res = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--run-dir", str(run_dir), "--cells", "fft"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo2 command -v sbatch" in c for c in calls), calls)
        self.assertTrue(any(" evo2 sbatch --parsable " in c for c in calls), calls)
        wait_res = subprocess.run(
            ["bash", str(WAIT_CELLS), "--once", str(run_dir)],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(wait_res.returncode, 0, wait_res.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo2 scontrol show job -o 20001" in c for c in calls), calls)

        # aggregate_cells.sh also defaults to the evo2 route in remote mode.
        remote_repo = self.tmp / "remote-repo"
        remote_run = remote_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000001"
        remote_run.mkdir(parents=True)
        (remote_run / "run.yaml").write_text("suite_id: cpu/fft\n", encoding="utf-8")
        (run_dir / "cells").mkdir(exist_ok=True)
        (run_dir / "cells/fft.runs").write_text(f"{remote_run}\n", encoding="utf-8")
        dest_repo = self.tmp / "dest-repo"
        dest_repo.mkdir()
        agg_res = subprocess.run(
            ["bash", str(AGGREGATE_CELLS), str(run_dir)],
            env={**env, "EVO2_REPO_DIR": str(dest_repo),
                 "EVO2_PYTHON": str(fake_python), "FAKE_PYTHON_LOG": str(python_log)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(agg_res.returncode, 0, agg_res.stdout + agg_res.stderr)
        fetched = dest_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000001/run.yaml"
        self.assertTrue(fetched.is_file())
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo2 hostname" in c for c in calls), calls)
        self.assertTrue(any(" evo2 cat " in c and "cells/fft.runs" in c for c in calls), calls)
        self.assertTrue(any(" evo2 tar " in c for c in calls), calls)
        self.assertEqual(
            python_log.read_text(encoding="utf-8").splitlines()[0],
            "scripts/publish_suite_runs.py",
        )

        # EVO2_SSH="" selects local execution for submit, wait and aggregate.
        (self.tmp / "ssh.calls").unlink()
        local_run = self.tmp / "run-local-host"
        local_res = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--run-dir", str(local_run), "--cells", "fft"],
            env={**env, "EVO2_SSH": ""},
            capture_output=True,
            text=True,
        )
        self.assertEqual(local_res.returncode, 0, local_res.stderr)
        self.assertTrue((local_run / "manifest.tsv").is_file())
        self.assertFalse((self.tmp / "ssh.calls").exists())
        local_wait = subprocess.run(
            ["bash", str(WAIT_CELLS), "--once", str(local_run)],
            env={**env, "EVO2_SSH": ""},
            capture_output=True,
            text=True,
        )
        self.assertEqual(local_wait.returncode, 0, local_wait.stderr)
        self.assertFalse((self.tmp / "ssh.calls").exists())

        local_repo = self.tmp / "local-repo"
        local_result = local_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000002"
        local_result.mkdir(parents=True)
        (local_result / "run.yaml").write_text("suite_id: cpu/fft\n", encoding="utf-8")
        (local_run / "cells").mkdir(exist_ok=True)
        (local_run / "cells/fft.runs").write_text(f"{local_result}\n", encoding="utf-8")
        local_agg = subprocess.run(
            ["bash", str(AGGREGATE_CELLS), str(local_run)],
            env={**env, "EVO2_SSH": "", "EVO2_REPO_DIR": str(local_repo),
                 "EVO2_PYTHON": str(fake_python), "FAKE_PYTHON_LOG": str(python_log)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(local_agg.returncode, 0, local_agg.stdout + local_agg.stderr)
        self.assertFalse((self.tmp / "ssh.calls").exists())
        self.assertEqual(
            python_log.read_text(encoding="utf-8").splitlines(),
            ["scripts/publish_suite_runs.py", str(local_result.resolve())],
        )

    def test_local_mode_refuses_hostname_mismatch(self):
        write_executable(self.bin / "squeue", FAKE_SQUEUE)
        write_executable(self.bin / "scontrol", FAKE_SCONTROL)
        run_dir = self.tmp / "run-local-mismatch"
        run_dir.mkdir()
        (run_dir / "manifest.tsv").write_text(
            "# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n"
            "fft\t20001\tperf\t00:30:00\t15\n",
            encoding="utf-8",
        )
        env = {**self.base_env, "FAKE_HOSTNAME": "EVO-X2"}
        checks = [
            (["bash", str(SUBMIT_CELLS), "--local", "--host", "evo3",
              "--run-dir", str(self.tmp / "run-mismatch"), "--cells", "fft"], "submit_cells"),
            (["bash", str(WAIT_CELLS), "--local", "--host", "evo3", "--once", str(run_dir)], "wait_cells"),
            (["bash", str(SUBMIT_PERF), "--local", "--host", "evo3", "--cells", "compute_t1"], "submit_perf"),
            (["bash", str(AGGREGATE_CELLS), "--local", "--host", "evo3", str(run_dir)], "aggregate_cells"),
        ]
        for cmd, label in checks:
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 2, (label, res.stdout, res.stderr))
            self.assertIn("hostname mismatch", res.stderr, (label, res.stderr))
            self.assertIn("local hostname check failed", res.stderr, (label, res.stderr))
            self.assertIn("expects 'EVO-X3'", res.stderr, (label, res.stderr))
        self.assertFalse((self.tmp / "sbatch").exists())
        self.assertFalse((self.tmp / "ssh.calls").exists())

        # With EVO2_SSH="" the same local check applies for the default evo2 target.
        no_ssh = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--cells", "compute_t1"],
            env={**env, "EVO2_SSH": "", "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(no_ssh.returncode, 2, no_ssh.stdout + no_ssh.stderr)
        self.assertIn("local hostname check failed", no_ssh.stderr)
        self.assertIn("expects 'EVO-X2'", no_ssh.stderr)

    def test_local_mode_with_explicit_host_checks_that_hosts_hostname(self):
        write_executable(self.bin / "squeue", FAKE_SQUEUE)
        write_executable(self.bin / "scontrol", FAKE_SCONTROL)
        env = {**self.base_env, "FAKE_HOSTNAME": "EVO-X3"}

        # submit_cells --local --host evo3 resolves evo3 and runs locally.
        run_dir = self.tmp / "run-local-evo3"
        res = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--local", "--host", "evo3",
             "--run-dir", str(run_dir), "--cells", "fft"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue((run_dir / "manifest.tsv").is_file())
        self.assertFalse((self.tmp / "ssh.calls").exists())

        # submit_perf_cells --local --host evo3 runs locally and uses evo3's work_root.
        perf = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--local", "--host", "evo3", "--cells", "compute_t1"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(perf.returncode, 0, perf.stderr)
        self.assertTrue((self.home / "bench-work/p147-3148/submitted.tsv").is_file())
        self.assertFalse((self.tmp / "ssh.calls").exists())

        # wait_cells --local --host evo3 checks the local hostname and queries local Slurm.
        wait = subprocess.run(
            ["bash", str(WAIT_CELLS), "--local", "--host", "evo3", "--once", str(run_dir)],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(wait.returncode, 0, wait.stderr)
        self.assertFalse((self.tmp / "ssh.calls").exists())

        # aggregate_cells --local --host evo3 publishes local runs without SSH.
        local_repo = self.tmp / "local-evo3-repo"
        local_result = local_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000003"
        local_result.mkdir(parents=True)
        (local_result / "run.yaml").write_text("suite_id: cpu/fft\n", encoding="utf-8")
        (run_dir / "cells").mkdir(exist_ok=True)
        (run_dir / "cells/fft.runs").write_text(f"{local_result}\n", encoding="utf-8")
        fake_py = self.bin / "fake-py-local"
        py_log = self.tmp / "py-local.argv"
        write_executable(fake_py, "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > \"$PY_LOG\"\n")
        agg = subprocess.run(
            ["bash", str(AGGREGATE_CELLS), "--local", "--host", "evo3", str(run_dir)],
            env={**env, "EVO2_REPO_DIR": str(local_repo), "EVO2_PYTHON": str(fake_py),
                 "PY_LOG": str(py_log)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(agg.returncode, 0, agg.stdout + agg.stderr)
        self.assertFalse((self.tmp / "ssh.calls").exists())

    def test_evo2_ssh_empty_with_explicit_host_keeps_ssh_to_that_host(self):
        write_executable(self.bin / "squeue", FAKE_SQUEUE)
        write_executable(self.bin / "scontrol", FAKE_SCONTROL)
        base = {**self.base_env, "EVO2_SSH": ""}

        # submit_cells still uses SSH to evo3 and checks evo3's remote hostname.
        bad_run = self.tmp / "run-empty-ssh-bad"
        bad = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--host", "evo3",
             "--run-dir", str(bad_run), "--cells", "fft"],
            env={**base, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(bad.returncode, 2, bad.stdout + bad.stderr)
        self.assertIn("remote hostname check failed", bad.stderr)
        self.assertNotIn("local hostname check failed", bad.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo3 hostname" in c for c in calls), calls)
        self.assertFalse((self.tmp / "sbatch").exists())

        ok_run = self.tmp / "run-empty-ssh-ok"
        ok = subprocess.run(
            ["bash", str(SUBMIT_CELLS), "--host", "evo3",
             "--run-dir", str(ok_run), "--cells", "fft"],
            env={**base, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo3 sbatch --parsable " in c for c in calls), calls)

        # submit_perf_cells still uses SSH to evo3.
        perf_bad = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--host", "evo3", "--cells", "compute_t1"],
            env={**base, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(perf_bad.returncode, 2, perf_bad.stdout + perf_bad.stderr)
        self.assertIn("remote hostname check failed", perf_bad.stderr)
        self.assertNotIn("local hostname check failed", perf_bad.stderr)
        perf_ok = subprocess.run(
            ["bash", str(SUBMIT_PERF), "--host", "evo3", "--cells", "compute_t1"],
            env={**base, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(perf_ok.returncode, 0, perf_ok.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo3 " in c and "sbatch --parsable" in c for c in calls), calls)

        # wait_cells still uses SSH to evo3.
        wait_bad = subprocess.run(
            ["bash", str(WAIT_CELLS), "--host", "evo3", "--once", str(ok_run)],
            env={**base, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(wait_bad.returncode, 2, wait_bad.stdout + wait_bad.stderr)
        self.assertIn("remote hostname check failed", wait_bad.stderr)
        wait_ok = subprocess.run(
            ["bash", str(WAIT_CELLS), "--host", "evo3", "--once", str(ok_run)],
            env={**base, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(wait_ok.returncode, 0, wait_ok.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo3 scontrol show job -o " in c for c in calls), calls)

        # aggregate_cells still uses SSH to evo3.
        remote_repo = self.tmp / "remote-evo3-repo"
        remote_run = remote_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000001"
        remote_run.mkdir(parents=True)
        (remote_run / "run.yaml").write_text("suite_id: cpu/fft\n", encoding="utf-8")
        (ok_run / "cells").mkdir(exist_ok=True)
        (ok_run / "cells/fft.runs").write_text(f"{remote_run}\n", encoding="utf-8")
        dest_repo = self.tmp / "dest-evo3-repo"
        dest_repo.mkdir()
        fake_py = self.bin / "fake-py-evo3"
        py_log = self.tmp / "py-evo3.argv"
        write_executable(fake_py, "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > \"$PY_LOG\"\n")
        agg_env = {
            **base,
            "EVO2_REPO_DIR": str(dest_repo),
            "EVO2_PYTHON": str(fake_py),
            "PY_LOG": str(py_log),
        }
        agg_bad = subprocess.run(
            ["bash", str(AGGREGATE_CELLS), "--host", "evo3", str(ok_run)],
            env={**agg_env, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(agg_bad.returncode, 2, agg_bad.stdout + agg_bad.stderr)
        self.assertIn("remote hostname check failed", agg_bad.stderr)
        agg_ok = subprocess.run(
            ["bash", str(AGGREGATE_CELLS), "--host", "evo3", str(ok_run)],
            env={**agg_env, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(agg_ok.returncode, 0, agg_ok.stdout + agg_ok.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo3 hostname" in c for c in calls), calls)
        self.assertTrue(any(" evo3 tar " in c for c in calls), calls)
        fetched = dest_repo / "data/results/evo2-zen5-16c/cpu/fft/20260101_000001/run.yaml"
        self.assertTrue(fetched.is_file())

    def test_wait_and_aggregate_cells_support_second_host_and_work_root(self):
        run_dir = self.tmp / "run-wait"
        run_dir.mkdir()
        (run_dir / "manifest.tsv").write_text(
            "# cell\tjob_id\tpartition\ttime_limit\tbudget_minutes\n"
            "latency\t20001\tperf\t00:30:00\t15\n",
            encoding="utf-8",
        )
        # wait_cells.sh refuses a wrong remote hostname before querying Slurm.
        wait_bad = subprocess.run(
            ["bash", str(WAIT_CELLS), "--host", "evo3", "--once", str(run_dir)],
            env={**self.base_env, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(wait_bad.returncode, 2)
        self.assertIn("hostname mismatch", wait_bad.stderr)
        bad_calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertFalse(any(" evo3 squeue " in c or " evo3 scontrol " in c for c in bad_calls), bad_calls)

        wait_res = subprocess.run(
            ["bash", str(WAIT_CELLS), "--host", "evo3", "--once", str(run_dir)],
            env={**self.base_env, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(wait_res.returncode, 0, wait_res.stderr)
        calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(" evo3 scontrol show job -o 20001" in c for c in calls), calls)

        # aggregate_cells.sh over SSH refuses a wrong remote hostname before reading or fetching.
        (self.tmp / "ssh.calls").unlink()
        local_repo = self.tmp / "repo"
        local_repo.mkdir()
        fake_py = self.bin / "fake-py"
        py_log = self.tmp / "py.argv"
        write_executable(fake_py, "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > \"$PY_LOG\"\n")
        ext_run = self.home / "bench-work/tenferro-latency/data/results/evo2-zen5-16c/cpu/latency/20001"
        ext_run.mkdir(parents=True)
        (ext_run / "run.yaml").write_text("suite_id: cpu/latency\n", encoding="utf-8")
        (run_dir / "cells").mkdir()
        (run_dir / "cells/latency.runs").write_text(f"{ext_run}\n", encoding="utf-8")
        agg_env = {
            **self.base_env,
            "EVO2_REPO_DIR": str(local_repo),
            "EVO2_PYTHON": str(fake_py),
            "PY_LOG": str(py_log),
            "FAKE_HOSTNAME": "EVO-X3",
        }
        agg_wrong_host = subprocess.run(
            ["bash", str(AGGREGATE_CELLS), "--host", "evo3", str(run_dir)],
            env={**agg_env, "FAKE_HOSTNAME": "EVO-X2"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(agg_wrong_host.returncode, 2)
        self.assertIn("hostname mismatch", agg_wrong_host.stderr)
        self.assertFalse(py_log.exists())
        agg_bad_calls = (self.tmp / "ssh.calls").read_text(encoding="utf-8").splitlines()
        self.assertFalse(any(" cat " in c or " tar " in c for c in agg_bad_calls), agg_bad_calls)

        agg_ssh_ok = subprocess.run(
            ["bash", str(AGGREGATE_CELLS), "--host", "evo3", str(run_dir)],
            env={**agg_env, "FAKE_HOSTNAME": "EVO-X3"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(agg_ssh_ok.returncode, 0, agg_ssh_ok.stderr)
        self.assertTrue(py_log.is_file())
        py_log.unlink()

        # aggregate_cells.sh uses evo3's work_root ($HOME/bench-work) for latency runs locally too.
        agg_ok = subprocess.run(
            ["bash", str(AGGREGATE_CELLS), "--host", "evo3", "--local", str(run_dir)],
            env=agg_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(agg_ok.returncode, 0, agg_ok.stderr)
        self.assertEqual(py_log.read_text(encoding="utf-8").splitlines()[1:], [str(ext_run.resolve())])

        # A worker-slot path inside evo3's work_root is still refused.
        worker_run = self.home / "bench-work/workers/slot1/data/results/evo2-zen5-16c/cpu/latency/20002"
        worker_run.mkdir(parents=True)
        (worker_run / "run.yaml").write_text("suite_id: cpu/latency\n", encoding="utf-8")
        (run_dir / "cells/latency.runs").write_text(f"{worker_run}\n", encoding="utf-8")
        agg_bad = subprocess.run(
            ["bash", str(AGGREGATE_CELLS), "--host", "evo3", "--local", str(run_dir)],
            env=agg_env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(agg_bad.returncode, 2)
        self.assertIn("worker slot", agg_bad.stderr)

    def test_latency_record_dir_honors_bench_work_root(self):
        checkout = self.tmp / "checkout"
        checkout.mkdir()
        work_root = self.home / "bench-work"
        dest = work_root / "tenferro-latency/run1"
        old = os.environ.get("BENCH_WORK_ROOT")
        os.environ["BENCH_WORK_ROOT"] = str(work_root)
        try:
            resolved = benchmark_layout.latency_record_dir(dest, checkout)
            self.assertEqual(resolved, dest.resolve())
            with self.assertRaises(ValueError):
                benchmark_layout.latency_record_dir(work_root / "workers/slot/run1", checkout)
        finally:
            if old is None:
                os.environ.pop("BENCH_WORK_ROOT", None)
            else:
                os.environ["BENCH_WORK_ROOT"] = old


class CrossHostComparisonRefusalTest(unittest.TestCase):
    """Proves before/after comparisons across different hosts are refused."""

    def _write_detector_run(self, path: Path, hostname: str, *, use_host_block: bool = True) -> Path:
        path.mkdir(parents=True)
        key = "case_a[faer]@t4"
        row = {
            "case_key": key,
            "case_id": "case_a",
            "provider": "faer",
            "threads": 4,
            "worker_count": 4,
            "status": "passed",
            "operations_per_sample": 1,
            "samples_ns": [1000] * 9,
        }
        (path / "samples_t4.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        (path / "case_status_t4.json").write_text(
            json.dumps({
                "case_status_version": 1,
                "suite_id": "cpu/session_matrix",
                "manifest_version": 3,
                "coverage": "quick",
                "effort": "scan",
                "selection_filter": None,
                "complete": True,
                "expected": [key],
                "selected": [key],
                "not_selected": [],
                "executed": [key],
                "unsupported": [],
                "failed": [],
                "missing": [],
                "noisy": [],
                "unexpected_rows": [],
                "duplicate_rows": [],
            }),
            encoding="utf-8",
        )
        meta = {
            "tenferro_rs": {"commit": "a" * 40, "dirty": False},
            "harness": {"commit": "c" * 40, "dirty": False},
            "collection": {"manifest_version": 3},
        }
        if use_host_block:
            meta["host"] = {"hostname": hostname}
        else:
            meta["environment"] = {"hostname": hostname}
        (path / "run_t4.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")
        return path

    def test_detect_regressions_refuses_cross_host_runs_from_host_or_environment_block(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for use_host_block in (True, False):
                sub = tmp / ("host_block" if use_host_block else "env_block")
                before = self._write_detector_run(sub / "before", "EVO-X2", use_host_block=use_host_block)
                after = self._write_detector_run(sub / "after", "EVO-X3", use_host_block=use_host_block)
                json_out = sub / "scan.json"
                res = subprocess.run(
                    [
                        sys.executable,
                        str(DETECTOR),
                        "scan",
                        "--baseline",
                        str(before),
                        "--candidate",
                        str(after),
                        "--json",
                        str(json_out),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
                self.assertIn("CHANGED_BASELINE", res.stdout)
                self.assertIn("different hosts", res.stdout)
                self.assertIn("EVO-X2", res.stdout)
                self.assertIn("EVO-X3", res.stdout)
                self.assertEqual(json.loads(json_out.read_text(encoding="utf-8"))["timing"], [])

    def test_toolkit_compare_runs_refuses_different_hosts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "benchmarks/suites").mkdir(parents=True)
            (root / "benchmarks/campaign.yaml").write_text(
                yaml.safe_dump({
                    "schema_version": 1,
                    "id": "fixture",
                    "measured": {
                        "name": "tenferro-rs",
                        "url": "https://github.com/tensor4all/tenferro-rs",
                        "pin_file": "pins/tenferro-rs.rev",
                        "extern_dir": "extern/tenferro-rs",
                        "build_script": "scripts/build.sh",
                        "binary": "bench",
                        "pin_env": {"rev": "REV", "dirty": "DIRTY", "dir": "DIR"},
                    },
                    "identities": ["library"],
                    "profiles_file": "benchmarks/profiles.yaml",
                    "suites_dir": "benchmarks/suites",
                    "data_dir": "data/results",
                    "result_dir": "result",
                    "engines": {"tenferro": "faer"},
                    "vendor_providers": ["faer"],
                    "page_name": "{library12}",
                    "default_invalidated_by": ["src/"],
                    "report": {
                        "library_label": "tenferro-rs",
                        "provider_label": "provider",
                        "harness_label": "harness",
                        "index_generator": "campaign-gen-index",
                        "setup_script": "scripts/setup.sh",
                    },
                }),
                encoding="utf-8",
            )
            runs = []
            for label, hostname in (("before", "EVO-X2"), ("after", "EVO-X3")):
                run_dir = root / "runs" / label
                run_dir.mkdir(parents=True)
                (run_dir / "r1-t1.csv").write_text(
                    "regime,family,dtype,m,n,k,batch,row,threads,status,total_ms,samples_ms,note\n"
                    'throughput,gemm,f64,64,64,64,1,tenferro,1,ok,1.0,"[1.0,1.0,1.0]",\n',
                    encoding="utf-8",
                )
                (run_dir / "run.yaml").write_text(
                    yaml.safe_dump({
                        "suite": "fixture",
                        "suite_sha256": "deadbeef",
                        "target_profile": "evo2-zen5-16c-smt-off",
                        "timing_policy": {"version": 2, "repetitions": 3},
                        "result_files": ["r1-t1.csv"],
                        "library": {"commit": "a" * 40, "features": ["native"]},
                        "harness": {"commit": "b" * 40},
                        "toolkit": {"commit": "c" * 40},
                        "host": {"hostname": hostname},
                        "threads": {"counts": [1], "cpu_sets": {"1": "0"}, "pinned": True},
                        "vendor": {"name": "faer", "build_env": ""},
                        "build": {"toolchain": {"rustc": "rustc 1.85"}},
                        "harness_env": {},
                    }),
                    encoding="utf-8",
                )
                runs.append(run_dir)
            previous_descriptor = descriptor._current
            try:
                with self.assertRaisesRegex(SystemExit, "different hosts"):
                    compare_runs.main([str(runs[0]), str(runs[1])], root=root)
            finally:
                descriptor._current = previous_descriptor


if __name__ == "__main__":
    unittest.main()
