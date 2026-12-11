"""The network-volume cache for the prepared GPU runtime (#403)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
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

    def test_an_unreadable_archive_or_manifest_is_a_miss(self):
        if os.geteuid() == 0:
            self.skipTest('root bypasses chmod 000 permission checks')
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'volume'
            entry = mount / 'runtime' / SHA_A
            write_bundle(entry)
            bundle = Path(directory) / '_gpu_environment'
            archive = entry / runtime_cache.ARCHIVE
            manifest = entry / runtime_cache.MANIFEST
            try:
                archive.chmod(0)
                self.assertEqual(runtime_cache.status(str(mount), SHA_A), 'miss')
                self.assertEqual(runtime_cache.lookup(str(mount), SHA_A, bundle), 'miss')
                self.assertFalse(bundle.exists())
                archive.chmod(0o644)
                manifest.chmod(0)
                self.assertEqual(runtime_cache.status(str(mount), SHA_A), 'miss')
                self.assertEqual(runtime_cache.lookup(str(mount), SHA_A, bundle), 'miss')
                self.assertFalse(bundle.exists())
            finally:
                archive.chmod(0o644)
                manifest.chmod(0o644)

    def test_copy_oserror_in_lookup_degrades_to_miss_and_cleans_up(self):
        for exc in (PermissionError('denied'), OSError('io failure')):
            with self.subTest(error=type(exc).__name__), tempfile.TemporaryDirectory() as directory:
                mount = Path(directory) / 'volume'
                write_bundle(mount / 'runtime' / SHA_A)
                bundle = Path(directory) / '_gpu_environment'
                with mock.patch.object(runtime_cache.shutil, 'copyfile', side_effect=exc):
                    self.assertEqual(runtime_cache.lookup(str(mount), SHA_A, bundle), 'miss')
                self.assertFalse(bundle.exists())

    def test_copy_oserror_on_manifest_cleans_archive_and_preserves_existing_transfer_files(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'volume'
            write_bundle(mount / 'runtime' / SHA_A, payload=b'cached bytes')
            bundle = Path(directory) / '_gpu_environment'
            bundle.mkdir()
            (bundle / 'runtime.parts.json').write_text('[]\n')
            (bundle / runtime_cache.MANIFEST).write_text('{"downloaded": true}\n')
            real_copyfile = shutil.copyfile

            def fail_on_manifest(src, dst, *args, **kwargs):
                if Path(src).name == runtime_cache.MANIFEST:
                    raise PermissionError('manifest unreadable')
                return real_copyfile(src, dst, *args, **kwargs)

            with mock.patch.object(runtime_cache.shutil, 'copyfile', side_effect=fail_on_manifest):
                self.assertEqual(runtime_cache.lookup(str(mount), SHA_A, bundle), 'miss')
            self.assertFalse((bundle / runtime_cache.ARCHIVE).exists())
            self.assertEqual((bundle / 'runtime.parts.json').read_text(), '[]\n')
            self.assertEqual((bundle / runtime_cache.MANIFEST).read_text(), '{"downloaded": true}\n')
            self.assertEqual(list(bundle.glob('*.partial-*')), [])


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

    def test_a_malformed_digest_is_fatal_for_the_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'output'
            output.write_text('')
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                code = runtime_cache.main(
                    ['probe', '--sha256', 'not-a-digest', '--github-output', str(output)])
            self.assertEqual(code, 1)
            self.assertIn('not a sha256 digest', stderr.getvalue())
            self.assertEqual(output.read_text(), '')

    def test_lookup_prints_bare_state_on_stdout_and_human_line_on_stderr(self):
        with tempfile.TemporaryDirectory() as directory:
            mount = Path(directory) / 'volume'
            write_bundle(mount / 'runtime' / SHA_A)
            bundle = Path(directory) / '_gpu_environment'
            for expected, args in (
                ('hit', ['lookup', '--sha256', SHA_A, '--mount', str(mount), '--bundle', str(bundle)]),
                ('miss', ['lookup', '--sha256', SHA_B, '--mount', str(mount), '--bundle', str(bundle)]),
                ('disabled', ['lookup', '--sha256', SHA_A, '--mount', str(Path(directory) / 'absent'),
                              '--bundle', str(bundle)]),
            ):
                with self.subTest(expected=expected):
                    stdout, stderr = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                        self.assertEqual(runtime_cache.main(args), 0)
                    self.assertEqual(stdout.getvalue(), f'{expected}\n')
                    self.assertEqual(stderr.getvalue(), f'runtime cache: {expected}\n')

    def test_mount_path_prints_configured_mount(self):
        with tempfile.TemporaryDirectory() as directory:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(runtime_cache.main(['mount-path', '--mount', directory]), 0)
            self.assertEqual(stdout.getvalue(), f'{directory}\n')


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

    def test_the_probe_step_executes_and_writes_the_output_the_transfer_reads(self):
        workflow = yaml.safe_load(
            (ROOT / '.github/workflows/benchmark-runpod-gpu.yml').read_text())
        steps = workflow['jobs']['run-gpu-benchmark']['steps']
        probe = next(step for step in steps if step.get('id') == 'runtime_cache')
        transfer = next(step for step in steps
                        if step.get('name') == 'Transfer prepared runtime from hosted runner')
        restore = next(step for step in steps
                       if step.get('name') == 'Verify and extract prepared runtime')
        self.assertEqual(transfer['if'], "steps.runtime_cache.outputs.hit != 'true'")
        self.assertEqual(restore['run'], 'bash scripts/ci/restore_gpu_environment.sh')
        self.assertIn('--sha256 "$GPU_RUNTIME_SHA256"', probe['run'])

        # Execute the workflow's own probe shell, with python3 symlinked to
        # sys.executable and a thin runtime_cache.py wrapper that only pins
        # --mount to a temporary volume (matching RestoreExecutionTest).
        # The step still writes the output that the transfer condition above
        # reads, and probing a single populated volume with SHA_A (hit) and
        # SHA_B (miss) also catches a hard-coded digest at runtime.
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory) / 'work'
            bin_dir = workdir / 'bin'
            bin_dir.mkdir(parents=True)
            (bin_dir / 'python3').symlink_to(sys.executable)
            ci_dir = workdir / 'scripts' / 'ci'
            ci_dir.mkdir(parents=True)
            (ci_dir / 'runtime_cache.py').write_text(
                'import os, sys\n'
                'from scripts.ci import runtime_cache\n'
                'argv = sys.argv[1:] + ["--mount", os.environ["STUB_CACHE_MOUNT"]]\n'
                'raise SystemExit(runtime_cache.main(argv))\n',
                encoding='utf-8',
            )
            mount = Path(directory) / 'volume'
            write_bundle(mount / 'runtime' / SHA_A)
            for state, sha in (('hit', SHA_A), ('miss', SHA_B)):
                with self.subTest(state=state):
                    output = Path(directory) / f'output-{state}'
                    output.write_text('')
                    env = os.environ.copy()
                    pythonpath = env.get('PYTHONPATH', '')
                    env['PYTHONPATH'] = f'{ROOT}:{pythonpath}' if pythonpath else str(ROOT)
                    env['GPU_RUNTIME_SHA256'] = sha
                    env['GITHUB_OUTPUT'] = str(output)
                    env['STUB_CACHE_MOUNT'] = str(mount)
                    env['PATH'] = f'{bin_dir}:{env.get("PATH", "")}'
                    result = subprocess.run(
                        ['bash', '-c', probe['run']], cwd=workdir, env=env,
                        text=True, capture_output=True, check=False)
                    self.assertEqual(result.returncode, 0, msg=result.stderr)
                    self.assertEqual(output.read_text(),
                                     f'hit={"true" if state == "hit" else "false"}\n'
                                     f'status={state}\n')


class RestoreExecutionTest(unittest.TestCase):
    """Execute the real restore_gpu_environment.sh fragment against a stubbed environment."""

    def _run_restore_fragment(
        self,
        workdir: Path,
        mount: Path,
        sha: str = SHA_A,
        *,
        verify_fail: bool = False,
        lookup_copy_error: bool = False,
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        ci_dir = workdir / 'scripts' / 'ci'
        ci_dir.mkdir(parents=True, exist_ok=True)
        log_path = workdir / 'calls.log'

        # Thin wrapper around the real runtime_cache.py CLI that pins --mount to
        # the temporary directory and logs every subcommand invoked by the shell.
        (ci_dir / 'runtime_cache.py').write_text(
            'import os, sys\n'
            'from pathlib import Path\n'
            'from unittest import mock\n'
            'from scripts.ci import runtime_cache\n'
            'cmd = sys.argv[1]\n'
            'with Path(os.environ["STUB_CALL_LOG"]).open("a", encoding="utf-8") as fh:\n'
            '    fh.write(f"runtime_cache:{cmd}\\n")\n'
            'argv = sys.argv[1:] + ["--mount", os.environ["STUB_CACHE_MOUNT"]]\n'
            'if cmd == "lookup" and os.environ.get("STUB_LOOKUP_COPY_ERROR") == "1":\n'
            '    with mock.patch.object(runtime_cache.shutil, "copyfile",\n'
            '                           side_effect=PermissionError("denied")):\n'
            '        raise SystemExit(runtime_cache.main(argv))\n'
            'raise SystemExit(runtime_cache.main(argv))\n',
            encoding='utf-8',
        )

        # Stub gpu_environment.py that records assemble/verify calls without needing
        # the real CUDA runtime archive.
        (ci_dir / 'gpu_environment.py').write_text(
            'import os, sys\n'
            'from pathlib import Path\n'
            'cmd = sys.argv[1]\n'
            'with Path(os.environ["STUB_CALL_LOG"]).open("a", encoding="utf-8") as fh:\n'
            '    fh.write(f"gpu_environment:{cmd}\\n")\n'
            'if cmd == "assemble":\n'
            '    bundle = Path("_gpu_environment")\n'
            '    (bundle / "runtime.parts.json").read_text()\n'
            '    (bundle / "runtime.tar.zst").write_bytes(b"assembled archive")\n'
            '    raise SystemExit(0)\n'
            'if cmd == "verify":\n'
            '    if os.environ.get("STUB_VERIFY_FAIL") == "1":\n'
            '        print("verify failed", file=sys.stderr)\n'
            '        raise SystemExit(1)\n'
            '    raise SystemExit(0)\n'
            'raise SystemExit(2)\n',
            encoding='utf-8',
        )

        env = os.environ.copy()
        pythonpath = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f'{ROOT}:{pythonpath}' if pythonpath else str(ROOT)
        env['GPU_RUNTIME_SHA256'] = sha
        env['GPU_BENCH_RUNTIME_BACKENDS'] = 'tenferro-cuda-trace,pytorch-cuda'
        env['STUB_CALL_LOG'] = str(log_path)
        env['STUB_CACHE_MOUNT'] = str(mount)
        env['STUB_VERIFY_FAIL'] = '1' if verify_fail else '0'
        env['STUB_LOOKUP_COPY_ERROR'] = '1' if lookup_copy_error else '0'
        # Ensure `python3` in the shell resolves to the test interpreter.
        bin_dir = workdir / 'bin'
        bin_dir.mkdir(exist_ok=True)
        python3_shim = bin_dir / 'python3'
        if not python3_shim.exists():
            python3_shim.symlink_to(sys.executable)
        env['PATH'] = f'{bin_dir}:{env.get("PATH", "")}'

        script_path = ROOT / 'scripts/ci/restore_gpu_environment.sh'
        result = subprocess.run(
            ['bash', '-c', 'source "$1"; prepare_verified_runtime', '_', str(script_path)],
            cwd=workdir,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        calls = log_path.read_text(encoding='utf-8').splitlines() if log_path.exists() else []
        return result, calls

    def test_hit_skips_assemble_and_store_and_runs_verify(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory) / 'work'
            mount = Path(directory) / 'volume'
            write_bundle(mount / 'runtime' / SHA_A, sha=SHA_A, payload=b'cached archive')
            result, calls = self._run_restore_fragment(workdir, mount, SHA_A)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertEqual(calls, ['runtime_cache:lookup', 'gpu_environment:verify'])
            self.assertIn('Prepared-runtime source: hit', result.stdout)
            self.assertEqual((workdir / '_gpu_environment' / runtime_cache.ARCHIVE).read_bytes(),
                             b'cached archive')

    def test_hit_verify_failure_prints_delete_hint_and_does_not_store(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory) / 'work'
            mount = Path(directory) / 'volume'
            write_bundle(mount / 'runtime' / SHA_A, sha=SHA_A, payload=b'bad cached archive')
            result, calls = self._run_restore_fragment(workdir, mount, SHA_A, verify_fail=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(
                calls,
                ['runtime_cache:lookup', 'gpu_environment:verify', 'runtime_cache:mount-path'],
            )
            self.assertIn(f'{mount}/runtime/{SHA_A}', result.stderr)
            self.assertIn('did not verify', result.stderr)

    def test_miss_with_downloaded_parts_assembles_verifies_and_stores(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory) / 'work'
            mount = Path(directory) / 'volume'
            mount.mkdir()
            bundle = workdir / '_gpu_environment'
            bundle.mkdir(parents=True)
            (bundle / 'runtime.parts.json').write_text('[]\n')
            (bundle / runtime_cache.MANIFEST).write_text(
                json.dumps({'archive_sha256': SHA_A}) + '\n')
            result, calls = self._run_restore_fragment(workdir, mount, SHA_A)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertEqual(
                calls,
                ['runtime_cache:lookup', 'gpu_environment:assemble',
                 'gpu_environment:verify', 'runtime_cache:store'],
            )
            self.assertIn('Prepared-runtime source: miss', result.stdout)
            self.assertEqual((mount / 'runtime' / SHA_A / runtime_cache.ARCHIVE).read_bytes(),
                             b'assembled archive')

    def test_miss_verify_failure_does_not_store_or_print_cache_hint(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory) / 'work'
            mount = Path(directory) / 'volume'
            mount.mkdir()
            bundle = workdir / '_gpu_environment'
            bundle.mkdir(parents=True)
            (bundle / 'runtime.parts.json').write_text('[]\n')
            (bundle / runtime_cache.MANIFEST).write_text(
                json.dumps({'archive_sha256': SHA_A}) + '\n')
            result, calls = self._run_restore_fragment(workdir, mount, SHA_A, verify_fail=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(
                calls,
                ['runtime_cache:lookup', 'gpu_environment:assemble', 'gpu_environment:verify'],
            )
            self.assertNotIn('did not verify', result.stderr)
            self.assertFalse((mount / 'runtime' / SHA_A).exists())

    def test_probe_hit_but_restore_miss_without_parts_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory) / 'work'
            mount = Path(directory) / 'volume'
            mount.mkdir()
            # Entry disappeared between probe and restore, so transfer parts were never downloaded.
            result, calls = self._run_restore_fragment(workdir, mount, SHA_A)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(calls, ['runtime_cache:lookup', 'runtime_cache:mount-path'])
            self.assertIn(f'{mount}/runtime/{SHA_A}', result.stderr)
            self.assertIn('runtime.parts.json', result.stderr)
            self.assertNotIn('Traceback', result.stderr)
            self.assertNotIn('FileNotFoundError', result.stderr)

    def test_probe_hit_but_copy_permission_error_fails_explicitly_without_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory) / 'work'
            mount = Path(directory) / 'volume'
            write_bundle(mount / 'runtime' / SHA_A, sha=SHA_A)
            result, calls = self._run_restore_fragment(
                workdir, mount, SHA_A, lookup_copy_error=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(calls, ['runtime_cache:lookup', 'runtime_cache:mount-path'])
            self.assertIn(f'{mount}/runtime/{SHA_A}', result.stderr)
            self.assertNotIn('Traceback', result.stderr)
            self.assertNotIn('PermissionError', result.stderr)


if __name__ == '__main__':
    unittest.main()
