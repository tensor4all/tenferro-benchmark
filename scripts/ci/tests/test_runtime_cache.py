"""The network-volume cache for the prepared GPU runtime (#403)."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from scripts.ci import runtime_cache

ROOT = Path(__file__).resolve().parents[3]
SHA_A = 'a' * 64
SHA_B = 'b' * 64


def write_bundle(bundle: Path, sha: str = SHA_A, payload: bytes = b'runtime') -> Path:
    bundle.mkdir(parents=True, exist_ok=True)
    archive = bundle / runtime_cache.ARCHIVE
    archive.write_bytes(payload)
    (bundle / runtime_cache.MANIFEST).write_text(
        json.dumps({'identity': {'platform': 'ubuntu-24.04-x86_64'},
                    'archive_sha256': sha}) + '\n')
    return archive


class StatusTest(unittest.TestCase):
    def test_an_unmounted_volume_is_disabled_not_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'absent'
            self.assertEqual(runtime_cache.status(str(mount), SHA_A), 'disabled')
            self.assertEqual(runtime_cache.lookup(str(mount), SHA_A), 'disabled')
            self.assertFalse(runtime_cache.store(str(mount), SHA_A))

    def test_an_absent_generation_is_a_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(runtime_cache.status(directory, SHA_A), 'miss')

    def test_a_hit_needs_both_files_and_a_matching_recorded_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            entry = Path(directory) / 'runtime' / SHA_A
            write_bundle(entry)
            self.assertEqual(runtime_cache.status(directory, SHA_A), 'hit')
            # A different expected digest must never read this entry.
            self.assertEqual(runtime_cache.status(directory, SHA_B), 'miss')
            (entry / runtime_cache.MANIFEST).write_text(
                json.dumps({'archive_sha256': SHA_B}) + '\n')
            self.assertEqual(runtime_cache.status(directory, SHA_A), 'miss')
            (entry / runtime_cache.MANIFEST).write_text('{not json')
            self.assertEqual(runtime_cache.status(directory, SHA_A), 'miss')
            (entry / runtime_cache.ARCHIVE).unlink()
            self.assertEqual(runtime_cache.status(directory, SHA_A), 'miss')

    def test_a_digest_is_validated_before_it_names_a_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for bad in ('', 'abc', '../../etc', SHA_A.upper() + 'x'):
                with self.subTest(sha=bad), self.assertRaises(runtime_cache.CacheError):
                    runtime_cache.status(directory, bad)


class LookupTest(unittest.TestCase):
    def test_a_hit_copies_the_entry_into_the_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'volume'
            entry = mount / 'runtime' / SHA_A
            write_bundle(entry, payload=b'verified runtime bytes')
            bundle = Path(directory) / '_gpu_environment'
            self.assertEqual(runtime_cache.lookup(str(mount), SHA_A, bundle), 'hit')
            self.assertEqual((bundle / runtime_cache.ARCHIVE).read_bytes(),
                             b'verified runtime bytes')
            self.assertEqual(
                json.loads((bundle / runtime_cache.MANIFEST).read_text())['archive_sha256'],
                SHA_A)
            # Reading the cache does not consume or rewrite it.
            self.assertTrue((entry / runtime_cache.ARCHIVE).is_file())

    def test_a_miss_leaves_no_bundle_behind(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'volume'
            mount.mkdir()
            bundle = Path(directory) / '_gpu_environment'
            self.assertEqual(runtime_cache.lookup(str(mount), SHA_A, bundle), 'miss')
            self.assertFalse(bundle.exists())


class StoreTest(unittest.TestCase):
    def test_only_a_bundle_with_an_archive_and_a_manifest_is_stored(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'volume'
            mount.mkdir()
            bundle = Path(directory) / '_gpu_environment'
            bundle.mkdir()
            with self.assertRaises(runtime_cache.CacheError):
                runtime_cache.store(str(mount), SHA_A, bundle)

    def test_a_stored_generation_is_read_back_unharmed(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'volume'
            mount.mkdir()
            bundle = Path(directory) / '_gpu_environment'
            write_bundle(bundle, payload=b'archive')
            self.assertTrue(runtime_cache.store(str(mount), SHA_A, bundle))
            entry = mount / 'runtime' / SHA_A
            self.assertEqual((entry / runtime_cache.ARCHIVE).read_bytes(), b'archive')
            self.assertEqual(runtime_cache.status(str(mount), SHA_A), 'hit')
            # No staging directory survives the write.
            self.assertEqual(sorted(p.name for p in (mount / 'runtime').iterdir()), [SHA_A])

    def test_two_generations_fit_on_the_volume_and_older_ones_go(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'volume'
            mount.mkdir()
            bundle = Path(directory) / '_gpu_environment'
            oldest = mount / 'runtime' / ('c' * 64)
            oldest.mkdir(parents=True)
            os.utime(oldest, (0, 0))
            write_bundle(bundle, sha=SHA_A)
            self.assertTrue(runtime_cache.store(str(mount), SHA_A, bundle))
            write_bundle(bundle, sha=SHA_B)
            self.assertTrue(runtime_cache.store(str(mount), SHA_B, bundle))
            # The current generation and the newest previous one survive; the
            # third is deleted whole, which is the 2 x ~4.3 GiB budget.
            kept = sorted(p.name for p in (mount / 'runtime').iterdir())
            self.assertEqual(kept, sorted([SHA_A, SHA_B]))

    def test_a_full_volume_skips_the_write_instead_of_failing(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'volume'
            mount.mkdir()
            bundle = Path(directory) / '_gpu_environment'
            write_bundle(bundle)
            usage = shutil.disk_usage(mount)
            full = type(usage)(usage.total, usage.used, 1)
            with mock.patch.object(runtime_cache.shutil, 'disk_usage', return_value=full):
                self.assertFalse(runtime_cache.store(str(mount), SHA_A, bundle))
            self.assertEqual(runtime_cache.status(str(mount), SHA_A), 'miss')

    def test_the_default_mount_comes_from_the_runpod_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'runpod_config.json'
            config.write_text(json.dumps({'network_volume_mount_path': '/mnt/volume'}) + '\n')
            self.assertEqual(runtime_cache.mount_path('', config), '/mnt/volume')
            self.assertEqual(runtime_cache.mount_path('/explicit', config), '/explicit')
            self.assertEqual(runtime_cache.root_dir('', config), Path('/mnt/volume/runtime'))
            self.assertEqual(runtime_cache.mount_path('', Path(directory) / 'missing'),
                             runtime_cache.DEFAULT_MOUNT)


class CliTest(unittest.TestCase):
    def test_probe_reports_a_hit_through_github_output(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'volume'
            write_bundle(mount / 'runtime' / SHA_A)
            output = Path(directory) / 'output'
            output.write_text('')
            with mock.patch('sys.stdout'):
                self.assertEqual(runtime_cache.main(
                    ['probe', '--sha256', SHA_A, '--mount', str(mount),
                     '--github-output', str(output)]), 0)
            self.assertIn('hit=true', output.read_text())
            with mock.patch('sys.stdout'):
                self.assertEqual(runtime_cache.main(
                    ['probe', '--sha256', SHA_B, '--mount', str(mount),
                     '--github-output', str(output)]), 0)
            self.assertIn('hit=false', output.read_text())

    def test_an_invalid_digest_exits_non_zero(self):
        with mock.patch('sys.stderr'):
            self.assertEqual(runtime_cache.main(['status', '--sha256', 'nope']), 1)


class RestoreWiringTest(unittest.TestCase):
    def test_the_restore_verifies_before_it_extracts_and_writes_back_only_on_a_miss(self):
        script = (ROOT / 'scripts/ci/restore_gpu_environment.sh').read_text()
        order = [script.index('runtime_cache.py lookup'),
                 script.index('gpu_environment.py verify'),
                 script.index('runtime_cache.py store'),
                 script.index('check-tar'),
                 script.index('tar -xf -')]
        self.assertEqual(order, sorted(order))
        # A cache hit must not re-assemble transfer parts, and the write-back is
        # guarded so a read-only or full volume cannot fail the run.
        assemble = script[script.index('if [[ "$cache_state" != hit ]]; then'):
                          script.index('gpu_environment.py assemble')]
        self.assertIn('!= hit', assemble)
        self.assertIn('runtime_cache.py store --sha256 "$GPU_RUNTIME_SHA256" || true', script)

    def test_the_runtime_transfer_is_skipped_exactly_on_a_cache_hit(self):
        workflow = yaml.safe_load(
            (ROOT / '.github/workflows/benchmark-runpod-gpu.yml').read_text())
        steps = workflow['jobs']['run-gpu-benchmark']['steps']
        probe = next(step for step in steps if step.get('id') == 'runtime_cache')
        self.assertIn('runtime_cache.py probe', probe['run'])
        self.assertIn('$GITHUB_OUTPUT', probe['run'])
        transfer = next(step for step in steps
                        if step.get('name') == 'Transfer prepared runtime from hosted runner')
        self.assertEqual(transfer['if'], "steps.runtime_cache.outputs.hit != 'true'")
        restore = next(step for step in steps
                       if step.get('name') == 'Verify and extract prepared runtime')
        self.assertEqual(restore['run'], 'bash scripts/ci/restore_gpu_environment.sh')


if __name__ == '__main__':
    unittest.main()
