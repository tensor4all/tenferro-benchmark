#!/usr/bin/env python3
"""run.yaml carries the hostinfo host block and the build toolchain."""
from argparse import Namespace
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import collect_run_metadata as meta  # noqa: E402
import validate_benchmark_suite as validate  # noqa: E402

HOST = {
    "cpu": "Fake CPU 9000",
    "logical_cpus": 16,
    "power": {
        "cpufreq_boost": "0",
        "governor": "performance",
        "platform_profile": "performance",
        "smt": {"active": "1", "control": "on"},
    },
    "numa": {"nodes": 2, "cpulists": {"0": "0-7", "1": "8-15"}},
    "smt_siblings": ["0,8", "1,9"],
    "l3_domains": ["0-3,8-11", "4-7,12-15"],
}
TOOLCHAIN = {
    "rustc": "rustc 1.99.1 (58cf8f9c3 2026-10-13)",
    "rustc_release": "1.99.1",
    "rustflags": "-C target-cpu=native",
    "target_cpu": "native",
}


class FakeHostinfo:
    """The campaign_toolkit.hostinfo surface this recorder calls."""

    def collect(self, root="/"):
        return dict(HOST)

    def toolchain(self, env=None, run=None):
        return dict(TOOLCHAIN)


class HostInfoMetadataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        # The interpreter probes (torch, JAX, Julia) are not what this test covers.
        replacements = {
            "campaign_hostinfo": FakeHostinfo(),
            "collect_python_backends": lambda: {},
            "collect_julia_backend": lambda: {"available": False, "reason": "test"},
        }
        for name, value in replacements.items():
            saved = getattr(meta, name)
            setattr(meta, name, value)
            self.addCleanup(setattr, meta, name, saved)

    def build_args(self):
        return Namespace(
            suite_id="cpu/einsum",
            target_profile="zen5-cpu",
            suite_file=Path("benchmarks/cpu/einsum.yaml"),
            timestamp="2026-11-01T00:00:00Z",
            tenferro_dir=None,
            tenferro_commit="abcdef1",
            features=[],
            harness_dir=self.tmp,
            command=None,
            collection_json=None,
            blas=None,
            cuda_device_ordinal=None,
        )

    def test_host_and_build_blocks_validate(self):
        output = self.tmp / "run.yaml"
        meta.write_yaml(output, meta.build_metadata(self.build_args()))
        run = yaml.safe_load(output.read_text())

        self.assertEqual(run["host"], HOST)
        self.assertEqual(run["build"], {"toolchain": TOOLCHAIN})
        self.assertIn("affinity", run["environment"])
        validator = validate.validator_for(validate.RUN_SCHEMA)
        validator.validate(run)

        # The optional collection profiles are accepted by the schema; run_all.sh
        # names them in the profile case that guards collection.
        run["target_profile"] = "zen2-cpu"
        validator.validate(run)
        run["target_profile"] = "evo2-zen5-16c"
        validator.validate(run)

    def test_old_manifest_without_host_still_validates(self):
        output = self.tmp / "run.yaml"
        meta.write_yaml(output, meta.build_metadata(self.build_args()))
        run = yaml.safe_load(output.read_text())
        del run["host"]
        del run["build"]
        validate.validator_for(validate.RUN_SCHEMA).validate(run)


SYNTH_SYSFS = Path("sys/devices/system/cpu")


def write_sysfs_tree(root: Path, *, whole_boost: str | None = None,
                    per_cpu_boost: dict[int, str] | None = None,
                    cpus: int = 4) -> Path:
    """A synthetic Linux root that ``campaign_toolkit.hostinfo.collect`` can read."""
    cpu_root = root / SYNTH_SYSFS
    cpu_root.mkdir(parents=True)
    (cpu_root / "online").write_text(f"0-{cpus - 1}\n")
    if whole_boost is not None:
        (cpu_root / "cpufreq").mkdir()
        (cpu_root / "cpufreq/boost").write_text(f"{whole_boost}\n")
    (cpu_root / "smt").mkdir()
    (cpu_root / "smt/active").write_text("1\n")
    (cpu_root / "smt/control").write_text("on\n")
    for cpu in range(cpus):
        cpufreq = cpu_root / f"cpu{cpu}/cpufreq"
        cpufreq.mkdir(parents=True)
        (cpufreq / "scaling_governor").write_text("performance\n")
        (cpufreq / "scaling_max_freq").write_text("3000000\n")
        if per_cpu_boost and cpu in per_cpu_boost:
            (cpufreq / "boost").write_text(f"{per_cpu_boost[cpu]}\n")
        topology = cpu_root / f"cpu{cpu}/topology"
        topology.mkdir()
        (topology / "thread_siblings_list").write_text(f"{cpu},{cpu + cpus}\n")
    (root / "proc").mkdir()
    (root / "proc/cpuinfo").write_text(
        "processor\t: 0\nmodel name\t: AMD Ryzen AI MAX+ 395 w/ Radeon 8060S\n"
    )
    return root


class PerCpuBoostFixtureTest(unittest.TestCase):
    """`host.power.cpufreq_boost_per_cpu` / `boost_disabled` in a hostinfo-shaped record.

    The fields come from the pinned `campaign_toolkit.hostinfo`, so a toolkit key
    rename fails here instead of at collection time on the measurement host.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def collect_run(self, host: dict) -> dict:
        class FixtureHostinfo(FakeHostinfo):
            def collect(self, root="/"):
                return dict(host)

        replacements = {
            "campaign_hostinfo": FixtureHostinfo(),
            "collect_python_backends": lambda: {},
            "collect_julia_backend": lambda: {"available": False, "reason": "test"},
        }
        for name, value in replacements.items():
            saved = getattr(meta, name)
            setattr(meta, name, value)
            self.addCleanup(setattr, meta, name, saved)
        output = self.tmp / "run.yaml"
        args = HostInfoMetadataTest.build_args(self)
        meta.write_yaml(output, meta.build_metadata(args))
        return yaml.safe_load(output.read_text())

    def test_per_cpu_boost_block_is_recorded_and_validates(self):
        from campaign_toolkit import hostinfo as toolkit_hostinfo

        # evo2's amd-pstate-epp shape: whole-host boost reads 1, every online CPU
        # exposes its own switch at 0.
        root = write_sysfs_tree(
            self.tmp / "sysfs",
            whole_boost="1",
            per_cpu_boost={0: "0", 1: "0", 2: "0", 3: "0"},
        )
        host = toolkit_hostinfo.collect(root=str(root))
        power = host["power"]
        self.assertEqual(power["cpufreq_boost_per_cpu"], {
            "online": "0-3",
            "values": {"0": "0", "1": "0", "2": "0", "3": "0"},
            "were_all_zero": True,
        })
        self.assertIs(power["boost_disabled"], True)
        self.assertEqual(toolkit_hostinfo.boost_decision(power)["decided_by"], "per_cpu")

        run = self.collect_run(host)
        self.assertEqual(run["host"]["power"]["cpufreq_boost_per_cpu"]["values"]["3"], "0")
        self.assertIs(run["host"]["power"]["boost_disabled"], True)
        validate.validator_for(validate.RUN_SCHEMA).validate(run)

    def test_per_cpu_boost_on_is_recorded_as_not_disabled(self):
        from campaign_toolkit import hostinfo as toolkit_hostinfo

        root = write_sysfs_tree(
            self.tmp / "sysfs",
            whole_boost="0",
            per_cpu_boost={0: "0", 1: "1", 2: "0", 3: "0"},
        )
        host = toolkit_hostinfo.collect(root=str(root))
        power = host["power"]
        per_cpu = power["cpufreq_boost_per_cpu"]
        self.assertIs(per_cpu["were_all_zero"], False)
        self.assertEqual(per_cpu["values"]["1"], "1")
        self.assertIs(power["boost_disabled"], False)

        run = self.collect_run(host)
        validate.validator_for(validate.RUN_SCHEMA).validate(run)
        self.assertIs(run["host"]["power"]["cpufreq_boost_per_cpu"]["were_all_zero"], False)


if __name__ == "__main__":
    unittest.main()
