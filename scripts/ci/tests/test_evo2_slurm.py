"""Contracts and offline checks for the evo2 Slurm submission path.

Never connects to evo2 or submits a Slurm job. Exercises the profile
registration, schema acceptance, sbatch header/guards, power-state verifier,
and idle-gate retry loop against temporary synthetic files only.
"""
from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[3]
SBATCH = ROOT / "scripts/evo2/run.sbatch"
PROFILES = ROOT / "benchmarks/profiles.yaml"

sys.path.insert(0, str(ROOT / "scripts"))


def make_fake_sysfs(root: Path, *, boost: str | None = "0", freq: str = "3000000",
                    governor: str = "performance", cpus: int = 4,
                    online: str | None = None,
                    per_cpu_boost: dict[int, str] | None = None) -> Path:
    sysfs = root / "cpu"
    (sysfs / "cpufreq").mkdir(parents=True)
    if online is not None:
        (sysfs / "online").write_text(f"{online}\n")
    else:
        (sysfs / "online").write_text(f"0-{cpus - 1}\n")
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
    def test_profile_is_maintained_and_keeps_9955hx_and_hx470(self):
        doc = yaml.safe_load(PROFILES.read_text(encoding="utf-8"))
        self.assertEqual(doc["maintained"], ["evo2-zen5-16c"])
        self.assertIn("ryzen-9955hx-cpu", doc["optional"])
        self.assertIn("zen5-cpu", doc["optional"])

    def test_runner_docs_name_r3_operator_gate_and_manual_9955hx_reference(self):
        doc_text = (ROOT / "docs/zen5-cpu-runner.md").read_text(encoding="utf-8")
        self.assertIn("r3 six-cell", doc_text)
        self.assertIn("operator gate", doc_text)
        self.assertIn("ryzen-9955hx-cpu", doc_text)
        self.assertIn("manual reference", doc_text)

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
                    "requested_measured_cpus": "0-7",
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
            "#SBATCH --cpus-per-task=16",
            "#SBATCH --mem=29000M",
            "#SBATCH --exclusive",
        ):
            self.assertIn(directive, self.text)

        for required in (
            "export BENCHMARK_TARGET_PROFILE=evo2-zen5-16c",
            "export PINNED_PLACEMENT=allocated",
            "scaling_max_freq",
            "3000000",
            "cpufreq/boost",
            "scripts/tenferro_checkout.sh",
            "tenferro_build_pin",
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

            cpuinfo.write_text("model name\t: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S\n")
            ok_upper = self._run_helper("verify_evo2_host", {"PATH": "/usr/bin:/bin", "EVO2_PROC_CPUINFO": str(cpuinfo)})
            self.assertEqual(ok_upper.returncode, 0, ok_upper.stderr)

            cpuinfo.write_text("model name\t: AMD Ryzen AI 9 HX 470 w/ Radeon 890M\n")
            bad = self._run_helper("verify_evo2_host", {"PATH": "/usr/bin:/bin", "EVO2_PROC_CPUINFO": str(cpuinfo)})
            self.assertEqual(bad.returncode, 2)

    def test_verify_evo2_power_state_enforces_boost_freq_and_governor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Whole-host boost=0 without per-CPU files succeeds.
            good_whole = make_fake_sysfs(root / "good_whole", boost="0")
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(good_whole)})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("boost=0 (whole-host)", res.stdout)
            self.assertIn("scaling_max_freq=3000000", res.stdout)

            # evo2 amd-pstate-epp quirk: whole-host boost=1 while every online
            # CPU's cpuN/cpufreq/boost=0 must pass (matches hostinfo.boost_decision).
            good_evo2_per_cpu = make_fake_sysfs(
                root / "good_evo2_per_cpu",
                boost="1",
                cpus=4,
                per_cpu_boost={0: "0", 1: "0", 2: "0", 3: "0"},
            )
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(good_evo2_per_cpu)})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("boost=0 (per-cpu, 4 CPUs; whole_host=1)", res.stdout)

            # Offline CPUs excluded by `online` do not cause false failure.
            good_offline = make_fake_sysfs(
                root / "good_offline",
                boost="1",
                cpus=4,
                online="0-1",
                per_cpu_boost={0: "0", 1: "0", 2: "1", 3: "1"},
            )
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(good_offline)})
            self.assertEqual(res.returncode, 0, res.stderr)

            # An online CPU with no cpuN directory must be skipped, not abort the
            # loop under `set -e` (the last one is the interesting case).
            good_missing_cpu_dir = make_fake_sysfs(
                root / "good_missing_cpu_dir",
                boost="1",
                cpus=3,
                online="0-3",
                per_cpu_boost={0: "0", 1: "0", 2: "0"},
            )
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(good_missing_cpu_dir)})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("boost=0 (per-cpu, 3 CPUs", res.stdout)

            # Whole-host boost=1 without complete per-CPU files fails.
            bad_boost = make_fake_sysfs(root / "bad_boost", boost="1")
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(bad_boost)})
            self.assertEqual(res.returncode, 2)

            # Partial per-CPU files are not a reason to ignore them: the CPUs
            # that expose a switch are read first, and the whole-host file only
            # covers the CPUs without one.
            # Some CPUs with, some without, all present ones 0, whole-host 1 ->
            # the missing CPUs fall back to whole-host boost=1, so refuse.
            bad_partial = make_fake_sysfs(
                root / "bad_partial",
                boost="1",
                cpus=4,
                per_cpu_boost={0: "0", 1: "0", 2: "0"},
            )
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(bad_partial)})
            self.assertEqual(res.returncode, 2)

            # Mirror case: some CPUs with, some without, whole-host 0 but one
            # per-CPU switch 1 must fail (previously the whole-host 0 won).
            bad_partial_per_cpu_on = make_fake_sysfs(
                root / "bad_partial_per_cpu_on",
                boost="0",
                cpus=4,
                per_cpu_boost={0: "0", 1: "1"},
            )
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(bad_partial_per_cpu_on)})
            self.assertEqual(res.returncode, 2)
            self.assertIn("cpu1/cpufreq/boost", res.stderr)

            # Partial per-CPU files, all 0, whole-host 0: the present switches
            # are verified individually and the whole-host file covers the rest.
            good_partial = make_fake_sysfs(
                root / "good_partial",
                boost="0",
                cpus=4,
                per_cpu_boost={0: "0", 1: "0"},
            )
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(good_partial)})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("boost=0 (per-cpu, 2 CPUs", res.stdout)

            # Partial per-CPU files with no whole-host switch leaves the CPUs
            # without a file unverified: refuse instead of assuming boost off.
            missing_whole_partial = make_fake_sysfs(
                root / "missing_whole_partial",
                boost=None,
                cpus=4,
                per_cpu_boost={0: "0"},
            )
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(missing_whole_partial)})
            self.assertEqual(res.returncode, 2)

            # Any online CPU with per-CPU boost=1 fails even when whole-host is 0.
            bad_per_cpu = make_fake_sysfs(
                root / "bad_per_cpu",
                boost="0",
                cpus=4,
                per_cpu_boost={0: "0", 1: "1", 2: "0", 3: "0"},
            )
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(bad_per_cpu)})
            self.assertEqual(res.returncode, 2)

            # Neither whole-host nor complete per-CPU boost fails closed.
            missing_boost = make_fake_sysfs(root / "missing_boost", boost=None)
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(missing_boost)})
            self.assertEqual(res.returncode, 2)

            bad_freq = make_fake_sysfs(root / "bad_freq", freq="5100000")
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(bad_freq)})
            self.assertEqual(res.returncode, 2)

            bad_gov = make_fake_sysfs(root / "bad_gov", governor="powersave")
            res = self._run_helper("verify_evo2_power_state", {"PATH": "/usr/bin:/bin", "EVO2_SYSFS_CPU": str(bad_gov)})
            self.assertEqual(res.returncode, 2)

    def test_collect_affinity_uses_per_cpu_boost_decision(self):
        import collect_run_metadata as crm

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evo2_sysfs = make_fake_sysfs(
                root / "evo2",
                boost="1",
                cpus=4,
                per_cpu_boost={0: "0", 1: "0", 2: "0", 3: "0"},
            )
            self.assertEqual(crm.collect_affinity(evo2_sysfs)["cpu_boost"], "disabled")

            boost_on_sysfs = make_fake_sysfs(
                root / "boost_on",
                boost="0",
                cpus=4,
                per_cpu_boost={0: "0", 1: "1", 2: "0", 3: "0"},
            )
            self.assertEqual(crm.collect_affinity(boost_on_sysfs)["cpu_boost"], "enabled")

            # Mirror case: some CPUs with, some without a per-CPU switch, whole
            # host 0 and one present per-CPU switch 1 (a whole-host-only
            # fallback would have recorded "disabled").
            partial_on = make_fake_sysfs(
                root / "partial_on",
                boost="0",
                cpus=4,
                per_cpu_boost={0: "0", 1: "1"},
            )
            self.assertEqual(crm.collect_affinity(partial_on)["cpu_boost"], "enabled")

            # Partial per-CPU switches, all 0: the whole-host file covers the
            # CPUs without one.
            partial_off = make_fake_sysfs(
                root / "partial_off",
                boost="0",
                cpus=4,
                per_cpu_boost={0: "0", 1: "0"},
            )
            self.assertEqual(crm.collect_affinity(partial_off)["cpu_boost"], "disabled")

            # Partial per-CPU switches and no whole-host file: unrecorded, not off.
            partial_unknown = make_fake_sysfs(
                root / "partial_unknown",
                boost=None,
                cpus=4,
                per_cpu_boost={0: "0"},
            )
            self.assertIsNone(crm.collect_affinity(partial_unknown)["cpu_boost"])

    def test_collect_affinity_records_the_row_mask_under_allocated_placement(self):
        import collect_run_metadata as crm

        saved = dict(os.environ)
        try:
            os.environ.update({
                "BENCHMARK_CPU_PINNING": "slurm",
                "BENCHMARK_CPU_PLACEMENT": "allocated",
                "BENCHMARK_MEASURED_CPUS": "0-31",
                "BENCHMARK_REQUESTED_MEASURED_CPUS": "0-7",
                "BENCHMARK_OBSERVER_CPUS": "",
                "RAYON_NUM_THREADS": "8",
            })
            affinity = crm.collect_affinity()
        finally:
            os.environ.clear()
            os.environ.update(saved)
        # The pinning row is what the record asks for; the allocation stays the
        # observed mask consumers compare `measured_cpus` with.
        self.assertEqual(affinity["requested_measured_cpus"], "0-7")
        self.assertEqual(affinity["placement"], "allocated")
        self.assertEqual(affinity["thread_budget"], "8")

    def test_wait_for_idle_allocation_passes_the_allocation_to_the_gate(self):
        env = {
            "PATH": "/usr/bin:/bin",
            "PINNED_IDLE_SECONDS": "0",
            "PINNED_RETRIES": "1",
            "PINNED_WAIT": "0",
        }
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            (fake_root / "scripts").mkdir()
            seen = fake_root / "idle_seen_cpus"
            # The real gate reads BENCHMARK_MEASURED_CPUS; record what it gets
            # instead of only stubbing a verdict.
            (fake_root / "scripts/benchmark_host_idle.sh").write_text(
                "assert_benchmark_host_idle() {\n"
                "    printf '%s' \"${BENCHMARK_MEASURED_CPUS:-}\n\" > \"$IDLE_SEEN_CPUS\"\n"
                "    return 0\n"
                "}\n"
            )
            env["IDLE_SEEN_CPUS"] = str(seen)
            res = self._run_helper(
                f'wait_for_idle_allocation "{fake_root}" "0-31"',
                env,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(seen.read_text().strip(), "0-31")

    def test_wait_for_idle_allocation_refuses_allow_busy_host(self):
        # The refusal must be the gate's own return code, not a textual absence
        # of `export BENCHMARK_ALLOW_BUSY_HOST=1` in the script.
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            (fake_root / "scripts").mkdir()
            res = self._run_helper(
                f'wait_for_idle_allocation "{fake_root}" "0-31"',
                {"PATH": "/usr/bin:/bin", "BENCHMARK_ALLOW_BUSY_HOST": "1"},
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("BENCHMARK_ALLOW_BUSY_HOST=1 is forbidden", res.stderr)

    def test_unknown_pinned_placement_is_refused(self):
        script = (
            "set -euo pipefail\n"
            f'source "{ROOT / "scripts/cpu_pinning.sh"}"\n'
            "apply_cpu_affinity 4\n"
        )
        res = subprocess.run(
            ["bash", "-c", script],
            env={
                "PATH": "/usr/bin:/bin",
                "BENCHMARK_TARGET_PROFILE": "evo2-zen5-16c",
                "PINNED_PLACEMENT": "bogus",
                "SLURM_JOB_ID": "1",
            },
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("neither 'declared' nor 'allocated'", res.stderr)

    def test_allocated_placement_refuses_a_narrow_allocation(self):
        script = (
            f'source "{ROOT / "scripts/cpu_pinning.sh"}"\n'
            "apply_cpu_affinity 4\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            status = Path(tmp) / "status"
            status.write_text("Name:\tbash\nCpus_allowed_list:\t0-7\n")
            res = subprocess.run(
                ["bash", "-c", script],
                env={
                    "PATH": "/usr/bin:/bin",
                    "BENCHMARK_TARGET_PROFILE": "evo2-zen5-16c",
                    "PINNED_PLACEMENT": "allocated",
                    "SLURM_JOB_ID": "1",
                    "BENCHMARK_PROC_STATUS": str(status),
                    "BENCHMARK_ALLOCATED_MIN_CPUS": "32",
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("fewer than the 32 of the whole node", res.stderr)

    def test_allocated_placement_tracks_online_node_width_without_weakening_guard(self):
        script = (
            "set -euo pipefail\n"
            f'source "{ROOT / "scripts/cpu_pinning.sh"}"\n'
            "apply_cpu_affinity 4\n"
            'printf "measured=%s\\n" "$BENCHMARK_MEASURED_CPUS"\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # SMT-off whole node (online=0-15): 0-15 passes, 0-7 is refused.
            sysfs_16 = root / "sysfs16"
            sysfs_16.mkdir()
            (sysfs_16 / "online").write_text("0-15\n", encoding="utf-8")
            status_16 = root / "status16"
            status_16.write_text("Name:\tbash\nCpus_allowed_list:\t0-15\n", encoding="utf-8")
            status_8 = root / "status8"
            status_8.write_text("Name:\tbash\nCpus_allowed_list:\t0-7\n", encoding="utf-8")

            ok = subprocess.run(
                ["bash", "-c", script],
                env={
                    "PATH": "/usr/bin:/bin",
                    "BENCHMARK_TARGET_PROFILE": "evo2-zen5-16c",
                    "PINNED_PLACEMENT": "allocated",
                    "SLURM_JOB_ID": "1",
                    "BENCHMARK_PROC_STATUS": str(status_16),
                    "BENCHMARK_SYSFS_CPU": str(sysfs_16),
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("measured=0-15", ok.stdout)

            narrow_16 = subprocess.run(
                ["bash", "-c", script],
                env={
                    "PATH": "/usr/bin:/bin",
                    "BENCHMARK_TARGET_PROFILE": "evo2-zen5-16c",
                    "PINNED_PLACEMENT": "allocated",
                    "SLURM_JOB_ID": "1",
                    "BENCHMARK_PROC_STATUS": str(status_8),
                    "BENCHMARK_SYSFS_CPU": str(sysfs_16),
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(narrow_16.returncode, 2)
            self.assertIn("fewer than the 16 of the whole node", narrow_16.stderr)

            # SMT-on node (online=0-31): 0-15 is narrower than the whole node and stays refused.
            sysfs_32 = root / "sysfs32"
            sysfs_32.mkdir()
            (sysfs_32 / "online").write_text("0-31\n", encoding="utf-8")
            narrow_32 = subprocess.run(
                ["bash", "-c", script],
                env={
                    "PATH": "/usr/bin:/bin",
                    "BENCHMARK_TARGET_PROFILE": "evo2-zen5-16c",
                    "PINNED_PLACEMENT": "allocated",
                    "SLURM_JOB_ID": "1",
                    "BENCHMARK_PROC_STATUS": str(status_16),
                    "BENCHMARK_SYSFS_CPU": str(sysfs_32),
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(narrow_32.returncode, 2)
            self.assertIn("fewer than the 32 of the whole node", narrow_32.stderr)

    def test_wait_for_idle_allocation_retries_and_exits_75_when_busy(self):
        env = {
            "PATH": "/usr/bin:/bin",
            "PINNED_IDLE_SECONDS": "0",
            "PINNED_RETRIES": "2",
            "PINNED_WAIT": "0",
        }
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
