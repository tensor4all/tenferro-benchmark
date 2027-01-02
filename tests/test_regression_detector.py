#!/usr/bin/env python3
"""Regression detector on synthetic report fixtures (tenferro-rs #1946 B5).

Covers missing cases, changed baselines, numerical/liveness/unsupported failures,
noisy data (INCONCLUSIVE), unbalanced order, A/A noise, and a deliberate timing
regression that only confirmation mode may call a regression.
"""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
DETECTOR = ROOT / "scripts/detect_regressions.py"
BASE, CAND = "a" * 40, "b" * 40
HARNESS = "c" * 40
KEY_A, KEY_B = "bdot_f64_b1024_m4n4k4_direct_alloc_auto[faer]@t4", "chain3_f64_n4_einsum_alloc[faer]@t4"
KEY_A_T1 = "bdot_f64_b1024_m4n4k4_direct_alloc_auto[faer]@t1"


def row(key, per_op, *, status="passed", workers=4, threads=4, noise=0.0):
    case_id, provider = key.split("[")[0], key.split("[")[1].split("]")[0]
    samples = [int(per_op * (1 + noise * ((i % 3) - 1))) for i in range(9)]
    return {"case_key": key, "case_id": case_id, "provider": provider, "threads": threads,
            "workload": "batched_dot", "dtype": "f64", "worker_count": workers,
            "execution_mode": "Managed", "route": {"output": "allocating"},
            "status": status, "correctness": status, "operations_per_sample": 1,
            "samples_ns": samples if status == "passed" else [],
            "error": "numerical mismatch" if status == "failed" else None}


def _write_thread_files(path, thread, rows, *, tenferro=BASE, manifest=3, expected=None, harness=HARNESS, dirty=False, hostname="h"):
    keys = [r["case_key"] for r in rows]
    expected = expected or keys
    (path / f"samples_t{thread}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    executed = [r["case_key"] for r in rows if r["status"] == "passed"]
    failed = [r["case_key"] for r in rows if r["status"] in ("failed", "timeout")]
    unsupported = [r["case_key"] for r in rows if r["status"] == "unsupported"]
    status = {"case_status_version": 1, "suite_id": "cpu/session_matrix", "manifest_version": manifest,
              "coverage": "quick", "effort": "scan", "selection_filter": None,
              "complete": not failed and set(executed + unsupported) == set(expected),
              "expected": expected, "selected": expected, "not_selected": [],
              "executed": executed, "unsupported": unsupported, "failed": failed,
              "missing": [k for k in expected if k not in keys], "noisy": [],
              "unexpected_rows": [], "duplicate_rows": []}
    (path / f"case_status_t{thread}.json").write_text(json.dumps(status))
    meta = {
        "tenferro_rs": {"commit": tenferro, "dirty": False},
        "harness": {"commit": harness, "dirty": dirty},
        "collection": {"manifest_version": manifest},
    }
    if hostname is not None:
        meta["environment"] = {"hostname": hostname}
    (path / f"run_t{thread}.yaml").write_text(yaml.safe_dump(meta))


def write_run(path, rows, *, tenferro=BASE, manifest=3, expected=None, harness=HARNESS, dirty=False, hostname="h"):
    path.mkdir(parents=True)
    _write_thread_files(path, 4, rows, tenferro=tenferro, manifest=manifest, expected=expected,
                        harness=harness, dirty=dirty, hostname=hostname)
    return path


def write_multithread_run(path, by_thread, *, tenferro=BASE, manifest=3, harness=HARNESS, dirty=False):
    path.mkdir(parents=True)
    for thread, (rows, hostname) in sorted(by_thread.items()):
        _write_thread_files(path, thread, rows, tenferro=tenferro, manifest=manifest,
                            harness=harness, dirty=dirty, hostname=hostname)
    return path


def declared_config(path, **overrides):
    config = yaml.safe_load((ROOT / "benchmarks/cpu/confirmation.yaml").read_text())
    config.update(status="declared", declared_before_candidate_results="2026-09-29T00:00:00Z",
                  library={"baseline_commit": BASE, "candidate_commit": CAND},
                  harness_commit=HARNESS, build={"profile": "release", "features": "native"},
                  host={"target_profile": "amd-cpu", "hostname": "h", "affinity": "none",
                        "provider": "faer"},
                  threads=[4], cases={"suite_id": "cpu/session_matrix", "manifest_version": 3,
                                      "coverage": "quick", "case_ids": None},
                  timing={"scope": "many_operations_single_interval", "cache_pool_state": "warm"},
                  repetitions={"warmups": 1, "runs": 9, "rounds": 2},
                  statistic="median_of_round_ratios",
                  thresholds={"relative": 0.05, "absolute_ns": 100},
                  noise={"max_cov": 0.05, "max_aa_relative_spread": 0.02,
                         "host_idle_guard": "enabled"})
    config.update(overrides)
    path.write_text(yaml.safe_dump(config))
    return path


def paired(root, arms, rows_for, *, order=None, tenferro=None, hostnames=None):
    root.mkdir(parents=True)
    order = order or [(1, arms[0]), (1, arms[1]), (2, arms[1]), (2, arms[0])]
    entries = []
    for rnd, arm in order:
        name = f"r{rnd:02d}_{arm}"
        write_run(
            root / name,
            rows_for(arm, rnd),
            tenferro=(tenferro or {}).get(arm, BASE if arm != "candidate" else CAND),
            hostname=(hostnames or {}).get(arm, "h"),
        )
        entries.append({"round": rnd, "arm": arm, "dir": name})
    (root / "plan.json").write_text(json.dumps({"order": entries, "threads": [4]}))
    return root


def run(*args):
    result = subprocess.run([sys.executable, str(DETECTOR), *map(str, args)],
                            capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


class ScanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_identical_runs_are_ok(self):
        b = write_run(self.tmp / "b", [row(KEY_A, 1000), row(KEY_B, 500)])
        c = write_run(self.tmp / "c", [row(KEY_A, 1000), row(KEY_B, 500)])
        code, out = run("scan", "--baseline", b, "--candidate", c)
        self.assertEqual(code, 0, out)
        self.assertIn("NO_SIGNAL", out)

    def test_deliberate_regression_is_only_a_suspicion_in_scan(self):
        b = write_run(self.tmp / "b", [row(KEY_A, 1000, noise=0.01)])
        c = write_run(self.tmp / "c", [row(KEY_A, 2000, noise=0.01)], tenferro=CAND)
        code, out = run("scan", "--baseline", b, "--candidate", c)
        self.assertEqual(code, 0, out)
        self.assertIn("SUSPECT_SLOWER", out)
        self.assertNotIn("| REGRESSION", out)

    def test_missing_case_is_deterministic(self):
        b = write_run(self.tmp / "b", [row(KEY_A, 1000), row(KEY_B, 500)])
        c = write_run(self.tmp / "c", [row(KEY_A, 1000)], expected=[KEY_A, KEY_B])
        code, out = run("scan", "--baseline", b, "--candidate", c)
        self.assertEqual(code, 2, out)
        self.assertIn("MISSING", out)

    def test_changed_baseline_is_deterministic(self):
        b = write_run(self.tmp / "b", [row(KEY_A, 1000)])
        c = write_run(self.tmp / "c", [row(KEY_A, 1000)], manifest=4)
        code, out = run("scan", "--baseline", b, "--candidate", c)
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)

    def test_different_hosts_are_refused_in_scan(self):
        b = write_run(self.tmp / "b_host", [row(KEY_A, 1000)], hostname="EVO-X2")
        c = write_run(self.tmp / "c_host", [row(KEY_A, 2000)], hostname="EVO-X3")
        json_out = self.tmp / "scan_host.json"
        code, out = run("scan", "--baseline", b, "--candidate", c, "--json", json_out)
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("different hosts", out)
        self.assertNotIn("2.000", out)
        self.assertNotIn("SUSPECT_SLOWER", out)
        payload = json.loads(json_out.read_text())
        self.assertEqual(payload["timing"], [])

        # Host validation must not depend on the baseline having case_status.
        (b / "case_status_t4.json").unlink()
        json_nostatus = self.tmp / "scan_host_nostatus.json"
        code, out = run("scan", "--baseline", b, "--candidate", c, "--json", json_nostatus)
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("different hosts", out)
        self.assertNotIn("2.000", out)
        self.assertEqual(json.loads(json_nostatus.read_text())["timing"], [])

    def test_multithread_later_file_host_mismatch_is_refused_in_scan(self):
        b = write_multithread_run(
            self.tmp / "b_mt",
            {
                1: ([row(KEY_A_T1, 1000, workers=1, threads=1)], "EVO-X2"),
                4: ([row(KEY_A, 1000, workers=4, threads=4)], "EVO-X2"),
            },
        )
        c = write_multithread_run(
            self.tmp / "c_mt",
            {
                1: ([row(KEY_A_T1, 1000, workers=1, threads=1)], "EVO-X2"),
                4: ([row(KEY_A, 2000, workers=4, threads=4)], "EVO-X3"),
            },
        )
        json_out = self.tmp / "scan_mt.json"
        code, out = run("scan", "--baseline", b, "--candidate", c, "--json", json_out)
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("run_t4.yaml", out)
        self.assertNotIn("2.000", out)
        self.assertEqual(json.loads(json_out.read_text())["timing"], [])

    def test_missing_hostname_metadata_is_not_treated_as_different_host_in_scan(self):
        b = write_run(self.tmp / "b_nohost", [row(KEY_A, 1000)], hostname=None)
        c = write_run(self.tmp / "c_withhost", [row(KEY_A, 1000)], hostname="EVO-X2")
        code, out = run("scan", "--baseline", b, "--candidate", c)
        self.assertEqual(code, 0, out)
        self.assertIn("NO_SIGNAL", out)

    def test_scan_refuses_sampled_thread_missing_its_metadata_file(self):
        b = write_multithread_run(
            self.tmp / "b_missing_meta",
            {
                1: ([row(KEY_A_T1, 1000, workers=1, threads=1)], "EVO-X2"),
                4: ([row(KEY_A, 1000, workers=4, threads=4)], "EVO-X2"),
            },
        )
        c = write_multithread_run(
            self.tmp / "c_missing_meta",
            {
                1: ([row(KEY_A_T1, 1000, workers=1, threads=1)], "EVO-X2"),
                4: ([row(KEY_A, 2000, workers=4, threads=4)], "EVO-X2"),
            },
        )
        (c / "run_t4.yaml").unlink()
        json_out = self.tmp / "scan_missing_meta.json"
        code, out = run("scan", "--baseline", b, "--candidate", c, "--json", json_out)
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("run_t4.yaml", out)
        self.assertNotIn("SUSPECT_SLOWER", out)
        self.assertEqual(json.loads(json_out.read_text())["timing"], [])

    def test_scan_refuses_declared_host_when_run_has_no_hostname(self):
        b = write_run(self.tmp / "b_unknown_host", [row(KEY_A, 1000)], hostname=None)
        c = write_run(self.tmp / "c_unknown_host", [row(KEY_A, 1000)], hostname=None)
        cfg = declared_config(self.tmp / "scan_declared_host.yaml")
        json_out = self.tmp / "scan_unknown_host.json"
        code, out = run("scan", "--baseline", b, "--candidate", c, "--config", cfg, "--json", json_out)
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("no recorded hostname", out)
        self.assertEqual(json.loads(json_out.read_text())["timing"], [])

    def test_scan_legacy_single_run_yaml_layout_passes_without_declared_host(self):
        def _to_legacy(path):
            (path / "run_t4.yaml").rename(path / "run.yaml")
            (path / "case_status_t4.json").rename(path / "case_status.json")
            return path

        b = _to_legacy(write_run(self.tmp / "b_legacy", [row(KEY_A, 1000)], hostname=None))
        c = _to_legacy(write_run(self.tmp / "c_legacy", [row(KEY_A, 1000)], hostname=None))
        code, out = run("scan", "--baseline", b, "--candidate", c)
        self.assertEqual(code, 0, out)
        self.assertIn("NO_SIGNAL", out)

    def test_worker_or_provider_mismatch_is_deterministic(self):
        b = write_run(self.tmp / "b", [row(KEY_A, 1000), row(KEY_B, 500)])
        c = write_run(self.tmp / "c", [row(KEY_A, 1000, workers=1), row(KEY_B, 500)])
        code, out = run("scan", "--baseline", b, "--candidate", c)
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("worker_count", out)
        other = dict(row(KEY_B, 500), provider="blas")
        c2 = write_run(self.tmp / "c2", [row(KEY_A, 1000), other])
        code, out = run("scan", "--baseline", b, "--candidate", c2)
        self.assertEqual(code, 2, out)
        self.assertIn("provider", out)

    def test_numerical_liveness_and_unsupported_failures(self):
        b = write_run(self.tmp / "b", [row(KEY_A, 1000), row(KEY_B, 500)])
        bad = row(KEY_A, 0, status="failed")
        hung = dict(row(KEY_B, 0, status="timeout"), error="no result within 900 s")
        c = write_run(self.tmp / "c", [bad, hung])
        code, out = run("scan", "--baseline", b, "--candidate", c)
        self.assertEqual(code, 2, out)
        self.assertIn("NUMERICAL_FAILURE", out)
        self.assertIn("LIVENESS_FAILURE", out)
        c2 = write_run(self.tmp / "c2", [row(KEY_A, 0, status="unsupported"), row(KEY_B, 500)])
        code, out = run("scan", "--baseline", b, "--candidate", c2)
        self.assertEqual(code, 2, out)
        self.assertIn("NEWLY_UNSUPPORTED", out)

class ConfirmTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.aa = paired(self.tmp / "aa", ("a", "b"), lambda arm, r: [row(KEY_A, 1000, noise=0.01)],
                         tenferro={"a": BASE, "b": BASE})

    def confirm(self, pdir, config, aa=True):
        args = ["confirm", "--config", config, "--paired-dir", pdir]
        if aa:
            args += ["--aa-dir", self.aa]
        return run(*args)

    def test_aa_characterization_needs_no_thresholds(self):
        code, out = run("aa", "--aa-dir", self.aa)
        self.assertEqual(code, 0, out)
        self.assertIn("Balanced order: yes", out)
        self.assertIn(KEY_A, out)

    def test_placeholder_config_is_refused(self):
        pdir = paired(self.tmp / "p", ("baseline", "candidate"), lambda arm, r: [row(KEY_A, 1000)])
        code, out = self.confirm(pdir, ROOT / "benchmarks/cpu/confirmation.yaml")
        self.assertEqual(code, 2, out)
        self.assertIn("not declared", out)

    def test_deliberate_regression_is_confirmed(self):
        pdir = paired(self.tmp / "p", ("baseline", "candidate"),
                      lambda arm, r: [row(KEY_A, 1000 if arm == "baseline" else 1500, noise=0.01)])
        code, out = self.confirm(pdir, declared_config(self.tmp / "c.yaml"))
        self.assertEqual(code, 1, out)
        self.assertIn("| REGRESSION", out)

    def test_small_difference_is_no_change(self):
        pdir = paired(self.tmp / "p", ("baseline", "candidate"),
                      lambda arm, r: [row(KEY_A, 1000 if arm == "baseline" else 1010, noise=0.01)])
        code, out = self.confirm(pdir, declared_config(self.tmp / "c.yaml"))
        self.assertEqual(code, 0, out)
        self.assertIn("NO_CHANGE", out)

    def test_noisy_unbalanced_or_uncharacterized_runs_are_inconclusive(self):
        noisy = paired(self.tmp / "noisy", ("baseline", "candidate"),
                       lambda arm, r: [row(KEY_A, 1000 if arm == "baseline" else 1500, noise=0.3)])
        code, out = self.confirm(noisy, declared_config(self.tmp / "c.yaml"))
        self.assertEqual(code, 0, out)
        self.assertIn("INCONCLUSIVE", out)
        self.assertIn("CoV", out)
        unbalanced = paired(self.tmp / "unbalanced", ("baseline", "candidate"),
                            lambda arm, r: [row(KEY_A, 1000 if arm == "baseline" else 1500, noise=0.01)],
                            order=[(1, "baseline"), (1, "candidate"), (2, "baseline"), (2, "candidate")])
        code, out = self.confirm(unbalanced, declared_config(self.tmp / "c.yaml"))
        self.assertIn("not balanced", out)
        self.assertEqual(code, 0, out)
        code, out = self.confirm(unbalanced, declared_config(self.tmp / "c.yaml"), aa=False)
        self.assertIn("INCONCLUSIVE", out)
        wide = paired(self.tmp / "wide", ("a", "b"),
                      lambda arm, r: [row(KEY_A, 1000 if arm == "a" else 1100, noise=0.01)],
                      tenferro={"a": BASE, "b": BASE})
        good = paired(self.tmp / "good", ("baseline", "candidate"),
                      lambda arm, r: [row(KEY_A, 1000 if arm == "baseline" else 1500, noise=0.01)])
        code, out = run("confirm", "--config", declared_config(self.tmp / "c.yaml"),
                        "--paired-dir", good, "--aa-dir", wide)
        self.assertEqual(code, 0, out)
        self.assertIn("A/A spread", out)

    def test_commit_that_differs_from_the_declaration_is_a_changed_baseline(self):
        pdir = paired(self.tmp / "p", ("baseline", "candidate"), lambda arm, r: [row(KEY_A, 1000)],
                      tenferro={"baseline": "d" * 40, "candidate": CAND})
        code, out = self.confirm(pdir, declared_config(self.tmp / "c.yaml"))
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)

    def test_different_hosts_are_refused_in_confirm(self):
        pdir = paired(self.tmp / "p_host", ("baseline", "candidate"), lambda arm, r: [row(KEY_A, 1000)],
                      hostnames={"baseline": "EVO-X2", "candidate": "EVO-X3"})
        json_out = self.tmp / "confirm_host.json"
        code, out = run(
            "confirm",
            "--config",
            declared_config(
                self.tmp / "c_host.yaml",
                host={"target_profile": "evo2-zen5-16c", "hostname": "EVO-X2", "affinity": "allocated", "provider": "faer"},
            ),
            "--paired-dir",
            pdir,
            "--aa-dir",
            self.aa,
            "--json",
            json_out,
        )
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("different hosts", out)
        self.assertEqual(json.loads(json_out.read_text())["timing"], [])

    def test_multithread_later_file_host_mismatch_is_refused_in_confirm(self):
        pdir = self.tmp / "p_mt"
        pdir.mkdir()
        order = [(1, "baseline"), (1, "candidate"), (2, "candidate"), (2, "baseline")]
        entries = []
        for rnd, arm in order:
            name = f"r{rnd:02d}_{arm}"
            t4_host = "EVO-X3" if (arm == "candidate" and rnd == 2) else "EVO-X2"
            write_multithread_run(
                pdir / name,
                {
                    1: ([row(KEY_A_T1, 1000, workers=1, threads=1)], "EVO-X2"),
                    4: ([row(KEY_A, 1000 if arm == "baseline" else 1500, workers=4, threads=4)], t4_host),
                },
                tenferro=BASE if arm == "baseline" else CAND,
            )
            entries.append({"round": rnd, "arm": arm, "dir": name})
        (pdir / "plan.json").write_text(json.dumps({"order": entries, "threads": [1, 4]}))
        aa_mt = paired(
            self.tmp / "aa_mt",
            ("a", "b"),
            lambda arm, r: [row(KEY_A, 1000, noise=0.01)],
            tenferro={"a": BASE, "b": BASE},
            hostnames={"a": "EVO-X2", "b": "EVO-X2"},
        )
        json_out = self.tmp / "confirm_mt.json"
        code, out = run(
            "confirm",
            "--config",
            declared_config(
                self.tmp / "c_mt.yaml",
                host={"target_profile": "evo2-zen5-16c", "hostname": "EVO-X2", "affinity": "allocated", "provider": "faer"},
                threads=[1, 4],
            ),
            "--paired-dir",
            pdir,
            "--aa-dir",
            aa_mt,
            "--json",
            json_out,
        )
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("run_t4.yaml", out)
        self.assertEqual(json.loads(json_out.read_text())["timing"], [])

    def test_missing_hostname_in_round_is_refused_when_host_is_declared_in_confirm(self):
        pdir = self.tmp / "p_missing_host"
        pdir.mkdir()
        order = [(1, "baseline"), (1, "candidate"), (2, "candidate"), (2, "baseline")]
        entries = []
        for rnd, arm in order:
            name = f"r{rnd:02d}_{arm}"
            host = None if (arm == "candidate" and rnd == 2) else "EVO-X2"
            write_run(
                pdir / name,
                [row(KEY_A, 1000 if arm == "baseline" else 1010, noise=0.01)],
                tenferro=BASE if arm == "baseline" else CAND,
                hostname=host,
            )
            entries.append({"round": rnd, "arm": arm, "dir": name})
        (pdir / "plan.json").write_text(json.dumps({"order": entries, "threads": [4]}))
        aa_same = paired(
            self.tmp / "aa_same",
            ("a", "b"),
            lambda arm, r: [row(KEY_A, 1000, noise=0.01)],
            tenferro={"a": BASE, "b": BASE},
            hostnames={"a": "EVO-X2", "b": "EVO-X2"},
        )
        json_out = self.tmp / "confirm_missing_host.json"
        code, out = run(
            "confirm",
            "--config",
            declared_config(
                self.tmp / "c_missing_host.yaml",
                host={"target_profile": "evo2-zen5-16c", "hostname": "EVO-X2", "affinity": "allocated", "provider": "faer"},
            ),
            "--paired-dir",
            pdir,
            "--aa-dir",
            aa_same,
            "--json",
            json_out,
        )
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("no recorded hostname", out)
        self.assertNotIn("NO_CHANGE", out)
        self.assertEqual(json.loads(json_out.read_text())["timing"], [])

    def test_multithread_missing_hostname_file_is_refused_when_host_is_declared_in_confirm(self):
        pdir = self.tmp / "p_mt_missing_host"
        pdir.mkdir()
        order = [(1, "baseline"), (1, "candidate"), (2, "candidate"), (2, "baseline")]
        entries = []
        for rnd, arm in order:
            name = f"r{rnd:02d}_{arm}"
            t4_host = None if (arm == "candidate" and rnd == 2) else "EVO-X2"
            write_multithread_run(
                pdir / name,
                {
                    1: ([row(KEY_A_T1, 1000, workers=1, threads=1)], "EVO-X2"),
                    4: ([row(KEY_A, 1000 if arm == "baseline" else 1010, workers=4, threads=4)], t4_host),
                },
                tenferro=BASE if arm == "baseline" else CAND,
            )
            entries.append({"round": rnd, "arm": arm, "dir": name})
        (pdir / "plan.json").write_text(json.dumps({"order": entries, "threads": [1, 4]}))
        aa_same = paired(
            self.tmp / "aa_mt_missing",
            ("a", "b"),
            lambda arm, r: [row(KEY_A, 1000, noise=0.01)],
            tenferro={"a": BASE, "b": BASE},
            hostnames={"a": "EVO-X2", "b": "EVO-X2"},
        )
        json_out = self.tmp / "confirm_mt_missing_host.json"
        code, out = run(
            "confirm",
            "--config",
            declared_config(
                self.tmp / "c_mt_missing_host.yaml",
                host={"target_profile": "evo2-zen5-16c", "hostname": "EVO-X2", "affinity": "allocated", "provider": "faer"},
                threads=[1, 4],
            ),
            "--paired-dir",
            pdir,
            "--aa-dir",
            aa_same,
            "--json",
            json_out,
        )
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("run_t4.yaml", out)
        self.assertEqual(json.loads(json_out.read_text())["timing"], [])

    def test_missing_hostname_in_aa_round_is_refused_when_host_is_declared_in_confirm(self):
        pdir = paired(
            self.tmp / "p_for_aa_missing",
            ("baseline", "candidate"),
            lambda arm, r: [row(KEY_A, 1000 if arm == "baseline" else 1010, noise=0.01)],
            hostnames={"baseline": "EVO-X2", "candidate": "EVO-X2"},
        )
        aa_missing = paired(
            self.tmp / "aa_missing_host",
            ("a", "b"),
            lambda arm, r: [row(KEY_A, 1000, noise=0.01)],
            tenferro={"a": BASE, "b": BASE},
            hostnames={"a": "EVO-X2", "b": None},
        )
        json_out = self.tmp / "confirm_aa_missing_host.json"
        code, out = run(
            "confirm",
            "--config",
            declared_config(
                self.tmp / "c_aa_missing_host.yaml",
                host={"target_profile": "evo2-zen5-16c", "hostname": "EVO-X2", "affinity": "allocated", "provider": "faer"},
            ),
            "--paired-dir",
            pdir,
            "--aa-dir",
            aa_missing,
            "--json",
            json_out,
        )
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("no recorded hostname", out)
        self.assertEqual(json.loads(json_out.read_text())["timing"], [])

    def test_multithread_absent_metadata_file_is_refused_when_host_is_declared_in_confirm(self):
        pdir = self.tmp / "p_mt_absent_meta"
        pdir.mkdir()
        order = [(1, "baseline"), (1, "candidate"), (2, "candidate"), (2, "baseline")]
        entries = []
        for rnd, arm in order:
            name = f"r{rnd:02d}_{arm}"
            write_multithread_run(
                pdir / name,
                {
                    1: ([row(KEY_A_T1, 1000, workers=1, threads=1)], "EVO-X2"),
                    4: ([row(KEY_A, 1000 if arm == "baseline" else 1010, workers=4, threads=4)], "EVO-X2"),
                },
                tenferro=BASE if arm == "baseline" else CAND,
            )
            entries.append({"round": rnd, "arm": arm, "dir": name})
        (pdir / "plan.json").write_text(json.dumps({"order": entries, "threads": [1, 4]}))
        # Delete the 4-thread metadata file while leaving 4-thread samples intact.
        (pdir / "r02_candidate" / "run_t4.yaml").unlink()
        aa_same = paired(
            self.tmp / "aa_mt_absent_meta",
            ("a", "b"),
            lambda arm, r: [row(KEY_A, 1000, noise=0.01)],
            tenferro={"a": BASE, "b": BASE},
            hostnames={"a": "EVO-X2", "b": "EVO-X2"},
        )
        cfg = declared_config(
            self.tmp / "c_mt_absent_meta.yaml",
            host={"target_profile": "evo2-zen5-16c", "hostname": "EVO-X2", "affinity": "allocated", "provider": "faer"},
            threads=[1, 4],
        )
        json_out = self.tmp / "confirm_mt_absent_meta.json"
        code, out = run(
            "confirm",
            "--config",
            cfg,
            "--paired-dir",
            pdir,
            "--aa-dir",
            aa_same,
            "--json",
            json_out,
        )
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("run_t4.yaml", out)
        self.assertNotIn("NO_CHANGE", out)
        self.assertEqual(json.loads(json_out.read_text())["timing"], [])

        # A canonical run.yaml copy alongside run_t1.yaml must not mask an absent run_t4.yaml.
        (pdir / "r02_candidate" / "run.yaml").write_text(
            (pdir / "r02_candidate" / "run_t1.yaml").read_text()
        )
        json_with_run_yaml = self.tmp / "confirm_mt_absent_meta_with_run_yaml.json"
        code, out = run(
            "confirm",
            "--config",
            cfg,
            "--paired-dir",
            pdir,
            "--aa-dir",
            aa_same,
            "--json",
            json_with_run_yaml,
        )
        self.assertEqual(code, 2, out)
        self.assertIn("CHANGED_BASELINE", out)
        self.assertIn("run_t4.yaml", out)
        self.assertNotIn("NO_CHANGE", out)
        self.assertEqual(json.loads(json_with_run_yaml.read_text())["timing"], [])

    def test_legacy_single_run_yaml_format_is_preserved_in_confirm(self):
        def _write_legacy_paired(root, arms, hostname):
            root.mkdir(parents=True)
            order = [(1, arms[0]), (1, arms[1]), (2, arms[1]), (2, arms[0])]
            entries = []
            for rnd, arm in order:
                name = f"r{rnd:02d}_{arm}"
                rdir = root / name
                write_run(
                    rdir,
                    [row(KEY_A, 1000 if arm != "candidate" else 1010, noise=0.01)],
                    tenferro=BASE if arm != "candidate" else CAND,
                    hostname=hostname,
                )
                # Convert to legacy single-file metadata/status layout (run.yaml + case_status.json).
                (rdir / "run_t4.yaml").rename(rdir / "run.yaml")
                (rdir / "case_status_t4.json").rename(rdir / "case_status.json")
                entries.append({"round": rnd, "arm": arm, "dir": name})
            (root / "plan.json").write_text(json.dumps({"order": entries, "threads": [4]}))
            return root

        pdir_host = _write_legacy_paired(self.tmp / "p_legacy_host", ("baseline", "candidate"), "EVO-X2")
        aa_host = _write_legacy_paired(self.tmp / "aa_legacy_host", ("a", "b"), "EVO-X2")
        cfg_host = declared_config(
            self.tmp / "c_legacy_host.yaml",
            host={"target_profile": "evo2-zen5-16c", "hostname": "EVO-X2", "affinity": "allocated", "provider": "faer"},
        )
        code, out = run(
            "confirm",
            "--config",
            cfg_host,
            "--paired-dir",
            pdir_host,
            "--aa-dir",
            aa_host,
        )
        self.assertEqual(code, 0, out)
        self.assertIn("NO_CHANGE", out)

        # Legacy single-file runs without recorded hostnames keep working when no host is declared.
        pdir_nohost = _write_legacy_paired(self.tmp / "p_legacy_nohost", ("baseline", "candidate"), None)
        aa_nohost = _write_legacy_paired(self.tmp / "aa_legacy_nohost", ("a", "b"), None)
        sys.path.insert(0, str(ROOT / "scripts"))
        import detect_regressions  # noqa: E402

        cfg_data = yaml.safe_load(cfg_host.read_text())
        cfg_data["host"] = {"target_profile": "amd-cpu", "hostname": None, "affinity": "none", "provider": "faer"}
        findings, verdicts = detect_regressions.confirm(
            cfg_data,
            detect_regressions.load_paired(pdir_nohost),
            detect_regressions.load_paired(aa_nohost),
        )
        self.assertEqual(findings, [])
        self.assertEqual(len(verdicts), 1)
        self.assertEqual(verdicts[0]["verdict"], "NO_CHANGE")


if __name__ == "__main__":
    unittest.main()
