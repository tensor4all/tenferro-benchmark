"""Production wiring: failed collection must still reach packaging/upload."""
from pathlib import Path
import subprocess
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[3]


class PartialWorkflowTest(unittest.TestCase):
    def workflow(self, name):
        return yaml.safe_load((ROOT/f'.github/workflows/{name}.yml').read_text())

    def test_cpu_packaging_and_upload_run_after_a_failed_collection(self):
        for name, job in (('benchmark-nightly-linux-cpu','linux-cpu'), ('benchmark-nightly-mac-cpu','mac-cpu')):
            steps=self.workflow(name)['jobs'][job]['steps']
            collect=next(step for step in steps if step.get('id')=='collect')
            package=next(step for step in steps if step.get('name')=="Package this collection's CPU results")
            upload=next(step for step in steps if step.get('name')=='Archive validated raw bundle')
            with self.subTest(workflow=name):
                self.assertIn('started_at=', collect['run'])
                self.assertIn('always()',package['if'])
                self.assertIn('prepare_result_bundle.py',package['run'])
                self.assertIn('dashboard-requirements.txt',package['run'])
                self.assertIn('always()',upload['if'])
                self.assertIn('ingestion.json',upload['if'])
                self.assertEqual(upload['with']['if-no-files-found'],'error')
                self.assertNotIn('continue-on-error',collect)
                self.assertTrue(any(step.get('if')=='failure()' and 'diagnostics' in step.get('with',{}).get('name','') for step in steps))

    def test_linux_cpu_packaging_does_not_download_uv_after_collection(self):
        # Run 50353359532 lost a completed collection because setup-uv could not
        # reach github.com from the host runner. The devcontainer already has the
        # prepared .venv, so packaging runs there instead.
        steps = self.workflow('benchmark-nightly-linux-cpu')['jobs']['linux-cpu']['steps']
        self.assertFalse([step for step in steps if str(step.get('uses', '')).startswith('astral-sh/setup-uv')])
        package = next(step for step in steps if step.get('name') == "Package this collection's CPU results")
        self.assertIn('devcontainer exec', package['run'])
        self.assertIn('.venv/bin/python', package['run'])

    def test_ingest_checkout_does_not_fetch_every_branch_and_tag(self):
        # Run 50378341899 died mid-transfer fetching all refs; the driver only
        # commits on top of a freshly fetched origin/main.
        steps = self.workflow('ingest-results')['jobs']['ingest']['steps']
        checkout = next(step for step in steps if step.get('name') == 'Checkout trusted ingestion implementation')
        self.assertEqual(checkout['with']['fetch-depth'], 1)

    def test_gpu_packaging_is_a_separate_always_step_and_diagnostics_stay(self):
        workflow=self.workflow('benchmark-runpod-gpu')
        steps=workflow['jobs']['run-gpu-benchmark']['steps']
        collect=next(step for step in steps if step.get('id')=='collect')
        package=next(step for step in steps if step.get('name')=="Package this collection's GPU results")
        upload=next(step for step in steps if step.get('name')=='Archive benchmark results')
        self.assertNotIn('check_gpu_run.py',collect['run'])
        self.assertIn('timestamp=$GPU_BENCH_TIMESTAMP',collect['run'])
        self.assertIn('always()',package['if'])
        self.assertIn('perf-issues-readback',package['if'])
        self.assertIn('prepare_result_bundle.py',package['run'])
        self.assertIn('always()',upload['if'])
        self.assertIn('publication.json',upload['if'])
        self.assertEqual(upload['with']['if-no-files-found'],'error')
        diagnostics=next(step for step in steps if step.get('name')=='Archive failed-run diagnostics')
        self.assertEqual(diagnostics['if'],'failure()')
        self.assertEqual(diagnostics['with']['name'],'runpod-gpu-diagnostics-${{ github.run_id }}')
        self.assertEqual(diagnostics['with']['retention-days'],7)
        self.assertEqual(diagnostics['with']['if-no-files-found'],'warn')
        runtime=[step for job in workflow['jobs'].values() for step in job.get('steps',[])
                 if step.get('uses')=='actions/upload-artifact@v4' and step['with']['name'].startswith('gpu-runtime-')]
        self.assertEqual(len(runtime),9)
        self.assertTrue(all(step['with']['retention-days']==7 for step in runtime))

    def test_dispatching_with_defaults_does_not_narrow_the_routine_arms(self):
        """A manual dispatch with defaults must collect the routine set, not a probe.

        The input used to default to the three arms without `jax-cuda`, so pressing
        "Run workflow" silently dropped the JAX control from all of a week's suites
        while every suite still completed and the bundle still validated.
        """
        workflow = self.workflow('benchmark-runpod-gpu')
        backends = workflow[True]['workflow_dispatch']['inputs']['backends']
        self.assertEqual(backends['default'], '')
        job = workflow['jobs']['run-gpu-benchmark']
        self.assertIn('jax-cuda', job['env']['GPU_BENCH_RUNTIME_BACKENDS'])
        # The routine manifest's own set is the fallback when the input is empty.
        self.assertIn('gpu_routine_selection.py', (ROOT/'scripts/run_gpu_suite.sh').read_text())

    def test_scheduled_gpu_collection_is_not_a_backend_probe(self):
        workflow = self.workflow('benchmark-runpod-gpu')
        job = workflow['jobs']['run-gpu-benchmark']
        # A scheduled run must not look like a filtered probe: it would skip the
        # routine controls and stop refreshing the routine reports.
        self.assertNotIn('GPU_BENCH_BACKENDS', job['env'])
        self.assertIn('jax-cuda', job['env']['GPU_BENCH_RUNTIME_BACKENDS'])
        collect = next(step for step in job['steps'] if step.get('id') == 'collect')
        self.assertEqual(collect['env']['GPU_BENCH_BACKENDS'], '${{ inputs.backends }}')
        package = next(step for step in job['steps']
                       if step.get('name') == "Package this collection's GPU results")
        self.assertIn('--backends "$GPU_BENCH_RUNTIME_BACKENDS"', package['run'])
        # The pod has no Rust toolchain, so both routine runners ship from the
        # hosted build job.
        build = next(step for step in workflow['jobs']['prepare-benchmark']['steps']
                     if step.get('id') == 'build')
        for binary in ('benchmark_gpu_linalg_ad', 'benchmark_gpu_public_api', 'benchmark_gpu_permutation'):
            self.assertIn(binary, build['run'])
        self.assertIn('artifact_paths', build['run'])
        verify = next(step for step in job['steps']
                      if step.get('name') == 'Verify hosted benchmark build')
        # The required set comes from the selected suites' drivers
        # (scripts/ci/gpu_binaries.py), not from a list beside the transfer step.
        self.assertIn('uv run python scripts/ci/gpu_binaries.py --suite "$REQUESTED_SUITE" '
                      '--directory target/release', verify['run'])
        self.assertIn('gpu_artifact.py', verify['run'])
        self.assertNotIn('|| continue', verify['run'])

    def test_gpu_dispatch_can_override_the_tenferro_ref_without_changing_the_pin(self):
        workflow = self.workflow('benchmark-runpod-gpu')
        inputs = workflow[True]['workflow_dispatch']['inputs']
        self.assertEqual(inputs['tenferro_ref']['default'], '')
        self.assertEqual(inputs['tenferro_ref']['type'], 'string')
        env = workflow['jobs']['prepare-benchmark']['env']
        self.assertEqual(env['TENFERRO_REF'], '${{ inputs.tenferro_ref }}')
        self.assertEqual(env['TENFERRO_UPDATE'], '1')

    def test_gpu_build_uses_locked_only_for_the_default_or_pinned_checkout(self):
        workflow = self.workflow('benchmark-runpod-gpu')
        steps = workflow['jobs']['prepare-benchmark']['steps']
        build = next(step['run'] for step in steps if step.get('id') == 'build')
        pin = subprocess.run(
            ['bash', '-c', 'source scripts/tenferro_checkout.sh; tenferro_build_pin .'],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout.strip()
        # Stop at Cargo: exercise the actual build arguments without CUDA or artifacts.
        stubs = '''
            export CUDA_HOME=/unused REQUESTED_SUITE=all TENFERRO_REF="$1"
            commit=$2
            git() { printf '%s\\n' "$commit"; }
            cargo() { printf '%s\\n' "$@"; exit 0; }
        '''
        for ref, commit, locked in (('', pin, True), ('tag', pin, True), ('main', 'a'*40, False)):
            with self.subTest(ref=ref):
                result = subprocess.run(
                    ['bash', '-c', stubs + build, 'build', ref, commit],
                    cwd=ROOT, check=True, capture_output=True, text=True,
                )
                args = result.stdout.splitlines()
                self.assertEqual(args[0], 'build')
                self.assertEqual('--locked' in args, locked)

    def test_every_gpu_dispatch_carries_its_purpose_into_the_run_record(self):
        workflow = self.workflow('benchmark-runpod-gpu')
        inputs = workflow[True]['workflow_dispatch']['inputs']
        # An unmarked dispatch counts as weekly (the strict direction), so the
        # default is the weekly attempt rather than an exemption.
        self.assertEqual(inputs['purpose']['default'], 'weekly')
        self.assertEqual(inputs['purpose']['options'], ['weekly', 'backfill', 'verify'])
        self.assertEqual(inputs['target']['default'], '')
        # The purpose has to reach the run record: weekly_gate.py reads it back
        # from the run name to count this week's dispatches. The readback family
        # keeps its title prefix, which ingestion excludes on, so a readback is
        # counted under its own purpose too.
        run_name = workflow['run-name']
        self.assertIn("inputs.purpose || 'weekly'", run_name)
        self.assertIn('inputs.target', run_name)
        self.assertIn("'RunPod readback (manual report)'", run_name)
        self.assertIn('[purpose={1} target={2}]', run_name)
        gate = next(step for step in workflow['jobs']['weekly-gate']['steps']
                    if step.get('id') == 'gate')
        self.assertEqual(gate['env']['PURPOSE'], '${{ inputs.purpose }}')
        self.assertEqual(gate['env']['TARGET'], '${{ inputs.target }}')
        self.assertEqual(gate['env']['RUN_ATTEMPT'], '${{ github.run_attempt }}')
        self.assertIn('--run-attempt "$RUN_ATTEMPT" --branch "$GITHUB_REF_NAME" '
                      '--purpose "$PURPOSE" --target "$TARGET"', gate['run'])
        # No re-run rents, so the renting job never starts on attempt 2.
        self.assertIn('github.run_attempt == 1', workflow['jobs']['start-runpod']['if'])
        self.assertNotIn('github.event_name', workflow['jobs']['start-runpod']['if'])
        # The budget is checked again where the money is spent.
        recheck = next(step for step in workflow['jobs']['start-runpod']['steps']
                       if step.get('name') == 'Re-check the dispatch budget before renting')
        self.assertIn('--purpose "$PURPOSE" --target "$TARGET"', recheck['run'])
        self.assertIn('--branch "$GITHUB_REF_NAME"', recheck['run'])
        self.assertIn("grep -qx 'proceed=true' \"$GITHUB_OUTPUT\"", recheck['run'])

    def test_pod_startup_steps_are_bounded_and_marked(self):
        workflow = self.workflow('benchmark-runpod-gpu')
        step = next(step for step in workflow['jobs']['start-runpod']['steps']
                    if step.get('id') == 'create_pod')
        run = step['run']
        self.assertIn('step() { echo "[startup ', run)
        self.assertIn('bounded() {', run)
        self.assertIn('TIMEOUT ($limit) in $name', run)
        self.assertIn('FAILED (exit $rc) in $name', run)
        self.assertIn('[ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]', run)
        for command in ('apt-get update', 'apt-get install', 'nvidia-smi',
                        'python3 /tmp/cuda_smoke_test.py', 'curl --connect-timeout',
                        'tar xzf', './bin/installdependencies.sh'):
            line = next(line for line in run.splitlines() if command in line)
            self.assertTrue(line.strip().startswith('bounded '), command)
        # The runner itself must stay alive for the whole benchmark job.
        runner = next(line for line in run.splitlines() if './run.sh --jitconfig' in line)
        self.assertNotIn('timeout', runner)
        self.assertNotIn('bounded', runner)

    def test_pod_startup_bounded_helper_reports_the_failed_step(self):
        workflow = self.workflow('benchmark-runpod-gpu')
        step = next(step for step in workflow['jobs']['start-runpod']['steps']
                    if step.get('id') == 'create_pod')
        run = step['run']
        start = run.index('bounded() {')
        end = run.index('\n}\n', start) + len('\n}\n')
        helper = run[start:end]
        for rc, expected in ((124, 'TIMEOUT (60s) in apt-get update'),
                             (137, 'TIMEOUT (60s) in apt-get update'),
                             (2, 'FAILED (exit 2) in apt-get update')):
            with self.subTest(rc=rc):
                script = (
                    'set -euo pipefail\n'
                    'timeout() { return "$FAKE_RC"; }\n'
                    f'{helper}\n'
                    'bounded "apt-get update" 60s 10s true\n'
                )
                result = subprocess.run(
                    ['bash', '-c', script],
                    env={'FAKE_RC': str(rc), 'PATH': '/usr/bin:/bin'},
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, rc)
                self.assertIn('[startup ', result.stdout)
                self.assertIn(expected, result.stdout)

    def test_only_the_jobs_that_read_run_history_may_do_so(self):
        # The workflow grants contents: read. Reading the run history for the budget
        # needs actions: read, so the two jobs that call `gh run list` grant it
        # themselves and every other job stays at the workflow default.
        workflow = self.workflow('benchmark-runpod-gpu')
        self.assertEqual(workflow['permissions'], {'contents': 'read'})
        granted = sorted(name for name, job in workflow['jobs'].items()
                         if 'actions' in (job.get('permissions') or {}))
        self.assertEqual(granted, ['start-runpod', 'weekly-gate'])
        for job in granted:
            self.assertEqual(workflow['jobs'][job]['permissions']['actions'], 'read')
            self.assertEqual(workflow['jobs'][job]['permissions']['contents'], 'read')

    def test_ingest_if_admits_only_success_failure_and_preserves_trust_conditions(self):
        condition=self.workflow('ingest-results')['jobs']['ingest']['if']
        self.assertIn('fromJSON(\'["success", "failure"]\')',condition)
        for trust in ('github.repository ==', 'head_repository.full_name == github.repository',
                      "!startsWith(github.event.workflow_run.display_title, 'RunPod readback (manual report)')"):
            self.assertIn(trust,condition)


if __name__ == '__main__':
    unittest.main()
