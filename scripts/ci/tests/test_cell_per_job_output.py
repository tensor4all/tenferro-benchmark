"""Per-job cell output contract for the probe cell template.

Runs the p455.4 cell template in rehearsal mode with fake probe binaries and
checks that two jobs of the same cell name write two files, that harvest.py
reads both per-job files and the legacy single-file layout, and that an
existing output file is never opened for writing.
"""
from __future__ import annotations

from pathlib import Path
import os
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE_SCRIPTS = ROOT / "data/probes/p455.4-157-35bdd415/scripts"

FAKE_PROBE = r"""#!/usr/bin/env bash
set -euo pipefail
arm= cell= sha= tag=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --arm) arm=$2; shift 2 ;;
        --cell) cell=$2; shift 2 ;;
        --sha) sha=$2; shift 2 ;;
        --tag) tag=$2; shift 2 ;;
        *) break ;;
    esac
done
threads=${2:-1}
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$arm" "$cell" "dot_general_into" "summary" "$threads" "$tag" "-" "-" "1.000" "ns/call" \
    "-" "-" "-" "-" "0" "$sha" "testhost" "3000" "16" "job=${SLURM_JOB_ID:-unset}"
"""

LEGACY_ROW = "\t".join([
    "a", "dot", "dot_general_into", "summary", "1", "legacy", "-", "-", "1.000", "ns/call",
    "-", "-", "-", "-", "0", "sha", "testhost", "3000", "16", "legacy",
])


class CellPerJobOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        scripts = self.root / "scripts"
        scripts.mkdir()
        for name in ("cell.sbatch", "harvest.py", "fsync.py"):
            (scripts / name).write_text((TEMPLATE_SCRIPTS / name).read_text(encoding="utf-8"),
                                        encoding="utf-8")
        (scripts / "cell.sbatch").chmod(0o755)
        (self.root / "bin").mkdir()
        for arm in ("a", "b"):
            probe = self.root / "bin" / f"probe-{arm}"
            probe.write_text(FAKE_PROBE, encoding="utf-8")
            probe.chmod(0o755)

    def run_job(self, job_id: int):
        env = os.environ.copy()
        env.update({
            "SLURM_SUBMIT_DIR": str(self.root),
            "SLURM_JOB_ID": str(job_id),
            "TT157_REHEARSE": "1",
        })
        return subprocess.run(
            ["bash", str(self.root / "scripts/cell.sbatch"), "dot"],
            cwd=self.root, env=env, text=True, capture_output=True,
        )

    def test_two_jobs_same_cell_write_and_harvest_reads_both_plus_legacy(self):
        first = self.run_job(1001)
        self.assertEqual(first.returncode, 0, first.stderr)
        second = self.run_job(1002)
        self.assertEqual(second.returncode, 0, second.stderr)

        job1 = self.root / "cells/dot-job1001.tsv"
        job2 = self.root / "cells/dot-job1002.tsv"
        self.assertTrue(job1.exists())
        self.assertTrue(job2.exists())
        self.assertNotIn("job=1002", job1.read_text(encoding="utf-8"))
        self.assertNotIn("job=1001", job2.read_text(encoding="utf-8"))

        legacy = self.root / "cells/dot.tsv"
        legacy.write_text(LEGACY_ROW + "\n", encoding="utf-8")

        harvest = subprocess.run(
            ["python3", str(self.root / "scripts/harvest.py")],
            cwd=self.root, text=True, capture_output=True,
        )
        self.assertEqual(harvest.returncode, 0, harvest.stderr)
        rows = (self.root / "rows.tsv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(
            len(rows),
            1 + len(job1.read_text(encoding="utf-8").splitlines())
            + len(job2.read_text(encoding="utf-8").splitlines()) + 1,
        )
        body = "\n".join(rows[1:])
        self.assertIn("job=1001", body)
        self.assertIn("job=1002", body)
        self.assertIn("\tlegacy", body)

    def test_existing_output_is_refused_not_overwritten(self):
        first = self.run_job(1001)
        self.assertEqual(first.returncode, 0, first.stderr)
        out = self.root / "cells/dot-job1001.tsv"
        before = out.read_text(encoding="utf-8")

        again = self.run_job(1001)
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("refusing to overwrite existing output", again.stderr)
        self.assertEqual(out.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
