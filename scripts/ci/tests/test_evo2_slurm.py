"""Contracts and offline checks for the evo2 Slurm submission path.

Never connects to evo2 or submits a Slurm job. Exercises the profile
registration, schema acceptance, sbatch header/guards, power-state verifier,
and idle-gate retry loop against temporary synthetic files only.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[3]
SBATCH = ROOT / "scripts/evo2/run.sbatch"
PROFILES = ROOT / "benchmarks/profiles.yaml"

sys.path.insert(0, str(ROOT / "scripts"))


def make_fake_sysfs(root: Path, *, boost: str = "0", freq: str = "3000000",
                    governor: str = "performance", cpus: int = 4,
                    per_cpu_boost: dict[int, str] | None = None) -> Path:
    sysfs = root / "cpu"
    (sysfs / "cpufreq").mkdir(parents=True)
    if boost is not None:
        (sysfs / "cpufreq" / "boost").write_text(f"{boost}\n")
    for idx in range(cpus):
        cpufreq = sysfs / f"cpu{idx}" / "cpufreq"
        cpufreq.mkdir(parents=True)
        (cpufreq / "scaling_max_freq").write_text(f"{freq}\n")
        (cpufreq / "scaling_governor").write_text(f"{governor}\n")
        if per_cpu_boost and idx in per_cpu_boost:
            (cpufreq / "boost").write_text(f"{per_cpu_boost[idx]}\n")
    return sysfs


class Evo2ProfileContractTest(unittest.TestCase):
    def test_profile_is_optional_and_keeps_hx470_history(self):
        doc = yaml.safe_load(PROFILES.read_text(encoding="utf-8"))
        self.assertEqual(doc["maintained"], ["ryzen-9955hx-cpu"])
        self.assertIn("evo2-zen5-16c", doc["optional"])
        self.assertIn("zen5-cpu", doc["optional"])

    def test_shared_profile_and_dashboard_label(self):
        from campaign_toolkit.descriptor import shared_profile
        import generate_dashboard as dashboard

        profile = shared_profile("evo2-zen5-16c")
        self.assertEqual(profile["cpu"], "AMD Ryzen AI MAX+ 395")
        self.assertEqual(profile["logical_cpus"], 32)
        self.assertEqual(profile["smt"], {"threads_per_core": 2, "sibling_offset": 16})
        self.assertEqual(dashboard.profile_label("evo2-zen5-16c"), "AMD Ryzen AI MAX+ 395")
        self.assertEqual(dashboard.family_of("evo2-zen5-16c"), "cpu")
        self.assertIn("evo2-zen5-16c", dashboard.PROFILE_ORDER)

    def test_schema_accepts_evo2_profile_and_allocated_slurm_placement(self):
        import validate_benchmark_suite as validate

        run = {
            "schema_version": 1,
            "target_profile": "evo2-zen5-16c",
            "suite_id": "cpu/einsum",
            "suite_file": "benchmarks/cpu/einsum.yaml",
            "timestamp": "2026-12-11T05:30:00Z",
            "tenferro_rs": {
                "path": "extern/tenferro-rs",
                "commit": "d87a554ba64117525dd5c2415b373f8ebd09891c",
                "dirty": False,
                "features": ["native"],
            },
            "environment": {
                "container": "none",
                "hostname": "evo2",
                "os": "Linux",
                "arch": "x86_64",
                "affinity": {
                    "pinning": "slurm",
                    "placement": "allocated",
                    "requested_measured_cpus": "0-31",
                    "observer_cpus": "",
                    "override_of": None,
                    "thread_budget": "8",
                    "measured_cpus": "0-31",
                    "l3_domains": ["0-7,16-23", "8-15,24-31"],
                    "cpu_boost": "disabled",
                    "scaling_governor": "performance",
                    "scaling_driver": "amd-pstate-epp",
                },
                "env": {
                    "BENCHMARK_TARGET_PROFILE": "evo2-zen5-16c",
                    "PINNED_PLACEMENT": "allocated",
                    "SLURM_JOB_ID": "42",
                    "SLURM_JOB_PARTITION": "bench",
                },
            },
        }
        validate.validator_for(validate.RUN_SCHEMA).validate(run)


class Evo2SbatchScriptTest(unittest.TestCase):
    def setUp(self):
        self.text = SBATCH.read_text(encoding="utf-8")

    def test_sbatch_syntax_is_valid(self):
        result = subprocess.run(["bash", "-n", str(SBATCH)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_sbatch_directives_and_guards(self):
        for directive in (
            "#SBATCH --partition=bench",
            "#SBATCH --nodes=1",
            "#SBATCH --ntasks=1",
            "#SBATCH --cpus-per-task=32",
            "#SBATCH --exclusive",
        ):
            self.assertIn(directive, self.text)

        for required in (
            "export BENCHMARK_TARGET_PROFILE=evo2-zen5-16c",
            "export PINNED_PLACEMENT=allocated",
            "scaling_max_freq",
            "3000000",
            "cpufreq/boost",
            "pins/tenferro-rs.rev",
            "./scripts/run_all.sh",
            "./scripts/run_cpu_public_api.sh",
            "./scripts/run_perf_issues.sh",
            "scripts/publish_suite_runs.py",
        ):
            self.assertIn(required, self.text)

        # Must refuse BENCHMARK_ALLOW_BUSY_HOST=1 rather than setting it.
        self.assertNotIn("export BENCHMARK_ALLOW_BUSY_HOST=1", self.text)

    def test_refuses_running_outside_slurm(self):
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}
        result = subprocess.run(["bash", str(SBATCH)], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("SLURM_JOB_ID", result.stderr)

    def _run_helper(self, snippet: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        script = f'set -euo pipefail\nEVO2_SBATCH_SOURCE_ONLY=1 source "{SBATCH}"\n{snippet}\n'
        return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)

    def test_verify_evo2_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            cpuinfo = Path(tmp) / "cpuinfo"
            cpuinfo.write_text("model name\t: AMD Ryzen AI MAX+ 395 w/ Radeon 8060S\n")
            ok = self._run_helper("verify_evo2_host", {"PATH": "/usr/bin:/bin", "EVO2_PROC_CPUINFO": str(cpuinfo)})
            self.assertEqual(ok.returncode, 0, ok.stderr)

            cpuinfo.write_text("model name\t: AMD Ryzen AI 9 HX 470 w/ Radeon 890M\n")
            bad = self._run_helper("verify_evo2_host", {"PATH": "/usr/bin:/bin", "EVO2_PROC_CPUINFO": str(cpuinfo)})
            self.assertEqual(bad.returncode, 2)

    def test_verify_evo2_power_state_enforces_boost_freq_and_governor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = make_fake_sysfs(root / "good", per_cpu_boost={0: "0", 1: "0"})
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(good)})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("boost=0 scaling_max_freq=3000000", res.stdout)

            bad_boost = make_fake_sysfs(root / "bad_boost", boost="1")
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(bad_boost)})
            self.assertEqual(res.returncode, 2)

            bad_per_cpu = make_fake_sysfs(root / "bad_per_cpu", per_cpu_boost={0: "0", 1: "1"})
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(bad_per_cpu)})
            self.assertEqual(res.returncode, 2)

            bad_freq = make_fake_sysfs(root / "bad_freq", freq="5100000")
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(bad_freq)})
            self.assertEqual(res.returncode, 2)

            bad_gov = make_fake_sysfs(root / "bad_gov", governor="powersave")
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(bad_gov)})
            self.assertEqual(res.returncode, 2)

    def test_wait_for_idle_allocation_retries_and_exits_75_when_busy(self):
        env = {
            "PATH": "/usr/bin:/bin",
            "PINNED_IDLE_SECONDS": "0",
            "PINNED_RETRIES": "2",
            "PINNED_WAIT": "0",
        }
        busy = self._run_helper(
            f'source "{ROOT}/scripts/benchmark_host_idle.sh"\n'
            'assert_benchmark_host_idle() { return 1; }\n'
            'wait_for_idle_allocation() {\n'
            '  local project_dir="$1" cpus="$2"\n'
            '  local seconds="${PINNED_IDLE_SECONDS:-3}" max_busy="${PINNED_MAX_BUSY:-0.05}"\n'
            '  local retries="${PINNED_RETRIES:-3}" wait_secs="${PINNED_WAIT:-30}"\n'
            '  local attempt\n'
            '  for attempt in $(seq 1 "$retries"); do\n'
            '    if BENCHMARK_MEASURED_CPUS="$cpus" assert_benchmark_host_idle; then return 0; fi\n'
            '    (( attempt < retries )) && sleep "$wait_secs"\n'
            '  done\n'
            '  return 75\n'
            '}\n'
            f'wait_for_idle_allocation "{ROOT}" "0-31"',
            env,
        )
        self.assertEqual(busy.returncode, 75)

        # Also test the real wait_for_idle_allocation with a busy /proc/stat hook via fake wrapper.
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            (fake_root / "scripts").mkdir()
            (fake_root / "scripts/benchmark_host_idle.sh").write_text(
                "assert_benchmark_host_idle() { return 1; }\n"
            )
            real_busy = self._run_helper(
                f'wait_for_idle_allocation "{fake_root}" "0-31"',
                env,
            )
            self.assertEqual(real_busy.returncode, 75)
            self.assertIn("exit 75", real_busy.stderr)

            (fake_root / "scripts/benchmark_host_idle.sh").write_text(
                "assert_benchmark_host_idle() { return 0; }\n"
            )
            real_idle = self._run_helper(
                f'wait_for_idle_allocation "{fake_root}" "0-31"',
                env,
            )
            self.assertEqual(real_idle.returncode, 0, real_idle.stderr)
            self.assertIn("idle_gate: cpus=0-31 idle", real_idle.stdout)


if __name__ == "__main__":
    unittest.main()
