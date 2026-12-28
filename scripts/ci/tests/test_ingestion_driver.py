import contextlib
import io
import json
import stat
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from scripts.ci.ingest_benchmark_results import commit_results, extract_archive


class ArchiveTest(unittest.TestCase):
    def test_unsafe_archives_are_rejected_before_any_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for bad in ('../escape', '/absolute', 'a/../escape', 'a\\b'):
                archive = root/'artifact.zip'
                with zipfile.ZipFile(archive, 'w') as zipped:
                    zipped.writestr('valid.txt', 'valid')
                    zipped.writestr(bad, 'bad')
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    extract_archive(archive, root/'unpacked')
                self.assertFalse((root/'unpacked').exists())
            with zipfile.ZipFile(root/'artifact.zip', 'w') as zipped:
                info = zipfile.ZipInfo('link')
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zipped.writestr(info, '/etc/passwd')
            with self.assertRaises(ValueError):
                extract_archive(root/'artifact.zip', root/'unpacked')


class SourceSelectionTest(unittest.TestCase):
    def test_rerun_selects_only_its_exact_attempt_and_dispatch_has_no_payload_code(self):
        from scripts.ci.tests import test_result_ingestion as fixtures
        from scripts.ci.ingest_benchmark_results import selected_source, request_publication
        fixture=fixtures.IngestionTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        run=dict(fixture.run,run_attempt=2,run_started_at='2026-10-18T00:30:00Z')
        older=dict(fixture.artifact,id=455,created_at='2026-10-18T00:00:00Z')
        current=dict(fixture.artifact,name='linux-cpu-benchmark-results-123-attempt2')
        with patch('scripts.ci.ingest_benchmark_results.gh_json',side_effect=[run,{'total_count':2,'artifacts':[older,current]}]):
            profile,source,artifact=selected_source(123)
        self.assertEqual((profile,source['run_attempt'],artifact['id']),('amd-cpu',2,456))
        cpu_jobs={'jobs':[{'name':'linux-cpu','conclusion':'success'}]}
        with patch('scripts.ci.ingest_benchmark_results.gh_json',
                   side_effect=[run,{'total_count':1,'artifacts':[older]},cpu_jobs]):
            with self.assertRaisesRegex(ValueError,'exactly one'):
                selected_source(123)
        with patch('scripts.ci.ingest_benchmark_results.subprocess.run') as post:
            request_publication()
        self.assertEqual(json.loads(post.call_args.kwargs['input']),{'event_type':'benchmark-results-ingested'})
        self.assertIn('repos/tensor4all/tenferro-benchmark/dispatches',post.call_args.args[0])

    def test_gated_gpu_slot_without_collection_is_a_no_op_but_a_lost_artifact_is_not(self):
        from scripts.ci.ingest_benchmark_results import selected_source
        run={'id':789,'run_attempt':1,'path':'.github/workflows/benchmark-runpod-gpu.yml',
             'run_started_at':'2026-10-18T08:00:00Z', 'head_branch':'main',
             'repository':{'full_name':'tensor4all/tenferro-benchmark'},
             'head_repository':{'full_name':'tensor4all/tenferro-benchmark'},
             'status':'completed', 'conclusion':'success'}
        no_artifacts={'total_count':0,'artifacts':[]}
        def jobs(conclusion):
            return {'jobs':[{'name':'Skip if this week\'s GPU results already exist','conclusion':'success'},
                            {'name':'Run GPU benchmark on RunPod','conclusion':conclusion}]}
        with patch('scripts.ci.ingest_benchmark_results.gh_json',side_effect=[run,no_artifacts,jobs('skipped')]) as api:
            self.assertIsNone(selected_source(789))
        self.assertIn('runs/789/attempts/1/jobs',api.call_args.args[0])
        with patch('scripts.ci.ingest_benchmark_results.gh_json',side_effect=[run,no_artifacts,jobs('success')]):
            with self.assertRaisesRegex(ValueError,'exactly one'):
                selected_source(789)
        cpu=dict(run,path='.github/workflows/benchmark-nightly-linux-cpu.yml')
        cpu_jobs={'jobs':[{'name':'linux-cpu','conclusion':'success'}]}
        with patch('scripts.ci.ingest_benchmark_results.gh_json',side_effect=[cpu,no_artifacts,cpu_jobs]):
            with self.assertRaisesRegex(ValueError,'exactly one'):
                selected_source(789)
        with patch('scripts.ci.ingest_benchmark_results.gh_json',
                   side_effect=[cpu,no_artifacts,{'jobs':[{'name':'linux-cpu','conclusion':'skipped'}]}]):
            self.assertIsNone(selected_source(789))

    def test_failed_gpu_run_whose_collection_never_ran_is_a_no_op_but_a_lost_artifact_is_not(self):
        from scripts.ci.ingest_benchmark_results import selected_source
        run={'id':790,'run_attempt':1,'path':'.github/workflows/benchmark-runpod-gpu.yml',
             'run_started_at':'2026-12-26T08:00:00Z', 'head_branch':'main',
             'repository':{'full_name':'tensor4all/tenferro-benchmark'},
             'head_repository':{'full_name':'tensor4all/tenferro-benchmark'},
             'status':'completed', 'conclusion':'failure'}
        no_artifacts={'total_count':0,'artifacts':[]}
        def jobs(conclusion):
            return {'jobs':[{'name':'Start ephemeral RunPod runner','conclusion':'failure'},
                            {'name':'Run GPU benchmark on RunPod','conclusion':conclusion}]}
        with patch('scripts.ci.ingest_benchmark_results.gh_json',side_effect=[run,no_artifacts,jobs('skipped')]):
            self.assertIsNone(selected_source(790))
        with patch('scripts.ci.ingest_benchmark_results.gh_json',side_effect=[run,no_artifacts,jobs('failure')]):
            with self.assertRaisesRegex(ValueError,'exactly one'):
                selected_source(790)

    def test_ingest_exits_zero_and_reports_skip_when_benchmark_job_was_skipped(self):
        from scripts.ci import ingest_benchmark_results as driver
        run={'id':791,'run_attempt':1,'path':'.github/workflows/benchmark-runpod-gpu.yml',
             'run_started_at':'2026-12-26T08:00:00Z', 'head_branch':'main',
             'repository':{'full_name':'tensor4all/tenferro-benchmark'},
             'head_repository':{'full_name':'tensor4all/tenferro-benchmark'},
             'status':'completed', 'conclusion':'failure'}
        jobs={'jobs':[{'name':'Start ephemeral RunPod runner','conclusion':'failure'},
                      {'name':'Run GPU benchmark on RunPod','conclusion':'skipped'}]}
        output=io.StringIO()
        with patch.object(driver,'gh_json',side_effect=[run,{'total_count':0,'artifacts':[]},jobs]), \
             patch('sys.argv',['ingest','--run-id','791']), contextlib.redirect_stdout(output):
            status=driver.main()
        self.assertEqual(status,0)
        self.assertIn('Run 791 skipped its collection job',output.getvalue())
        self.assertIn('no results to ingest',output.getvalue())

    def test_ingest_fails_when_benchmark_job_failed_and_artifact_is_missing(self):
        from scripts.ci import ingest_benchmark_results as driver
        run={'id':792,'run_attempt':1,'path':'.github/workflows/benchmark-runpod-gpu.yml',
             'run_started_at':'2026-12-26T08:00:00Z', 'head_branch':'main',
             'repository':{'full_name':'tensor4all/tenferro-benchmark'},
             'head_repository':{'full_name':'tensor4all/tenferro-benchmark'},
             'status':'completed', 'conclusion':'failure'}
        jobs={'jobs':[{'name':'Start ephemeral RunPod runner','conclusion':'success'},
                      {'name':'Run GPU benchmark on RunPod','conclusion':'failure'}]}
        with patch.object(driver,'gh_json',side_effect=[run,{'total_count':0,'artifacts':[]},jobs]), \
             patch('sys.argv',['ingest','--run-id','792']):
            with self.assertRaisesRegex(ValueError,'exactly one'):
                driver.main()


class CommitRaceTest(unittest.TestCase):
    def test_race_replays_only_results_and_preserves_competing_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            remote, ingest, competitor = root/'remote.git', root/'ingest', root/'competitor'
            def run(*args):
                return subprocess.run(['git', *map(str, args)], capture_output=True, text=True, check=True)
            run('init', '--bare', '--initial-branch=main', remote)
            run('clone', remote, competitor)
            run('-C', competitor, 'config', 'user.email', 'fixture@example.invalid')
            run('-C', competitor, 'config', 'user.name', 'Fixture')
            (competitor/'README.md').write_text('baseline')
            run('-C', competitor, 'add', 'README.md')
            run('-C', competitor, 'commit', '-m', 'baseline')
            run('-C', competitor, 'push', 'origin', 'main')
            run('clone', remote, ingest)
            source = {'run_id': 123, 'run_attempt': 1, 'artifact_id': 456}
            receipt = {'schema_version': 1, 'target_profile': 'amd-cpu', 'suite_id': 'cpu/einsum',
                       'collected_at': '2026-10-18T00:00:00Z', 'source': source, 'files': {}}
            payload = {'result/amd-cpu/cpu/einsum.md': b'validated report',
                       'result/amd-cpu/cpu/einsum.summary.json': b'{"timestamp":"2026-10-18T00:00:00Z"}'}
            original = subprocess.run
            raced = False
            merged_branches = []
            def merge(branch, commit, title):
                # Stands in for the PR merge: lands the exact commit or reports a moved main.
                merged_branches.append(branch)
                landed = original(['git', '-C', str(ingest), 'push', 'origin', f'{commit}:refs/heads/main'],
                                  capture_output=True, text=True)
                return commit if landed.returncode == 0 else None
            def racing_run(args, **kwargs):
                nonlocal raced
                if args[:3] == ['git', '-C', str(ingest)] and 'push' in args and not raced:
                    raced = True
                    (competitor/'README.md').write_text('unrelated concurrent change')
                    run('-C', competitor, 'add', 'README.md')
                    run('-C', competitor, 'commit', '-m', 'competing change')
                    run('-C', competitor, 'push', 'origin', 'main')
                return original(args, **kwargs)
            with patch('scripts.ci.ingest_benchmark_results.subprocess.run', side_effect=racing_run), \
                 patch('scripts.ci.ingest_benchmark_results.merge_through_pull_request', side_effect=merge):
                decisions, commit = commit_results(ingest, [(receipt, payload)], source)
            self.assertTrue(raced)
            self.assertEqual(merged_branches, ['ingest/run-123-attempt-1'] * 2)
            self.assertIn('ingest/run-123-attempt-1', run('--git-dir', remote, 'branch', '--list').stdout)
            self.assertEqual(decisions, {'cpu/einsum': 'accepted'})
            self.assertEqual((ingest/'README.md').read_text(), 'unrelated concurrent change')
            changed = set(run('-C', ingest, 'show', '--format=', '--name-only', commit).stdout.splitlines())
            self.assertEqual(changed, set(payload) | {'result/amd-cpu/cpu/einsum.provenance.json'})
            self.assertEqual(run('--git-dir', remote, 'rev-parse', 'main').stdout.strip(), commit)
            self.assertEqual(commit_results(ingest, [(receipt, payload)], source), ({'cpu/einsum': 'duplicate'}, None))


class PullRequestMergeTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.responses = {}
        def fake(*args, check=True):
            self.calls.append(args)
            for key, (code, body) in self.responses.items():
                if key in args:
                    return subprocess.CompletedProcess(args, code, json.dumps(body), 'error' if code else '')
            raise AssertionError(f'unexpected call {args}')
        patcher = patch('scripts.ci.ingest_benchmark_results.gh_pull_request', side_effect=fake)
        patcher.start()
        self.addCleanup(patcher.stop)

    def checks(self, *runs):
        return {'check_runs': [{'name': name, 'status': status, 'conclusion': conclusion,
                                'started_at': started} for name, status, conclusion, started in runs]}

    def test_opens_pr_waits_for_required_checks_and_merges_the_pinned_commit(self):
        from scripts.ci.ingest_benchmark_results import merge_through_pull_request
        listing = 'repos/tensor4all/tenferro-benchmark/pulls?head=tensor4all:ingest/run-1-attempt-1&state=open'
        self.responses = {listing: (0, []), 'repos/tensor4all/tenferro-benchmark/pulls': (0, {'number': 7}),
                          'repos/tensor4all/tenferro-benchmark/pulls/7/merge': (0, {'sha': 'squashed'})}
        rules = [{'type': 'deletion'}, {'type': 'required_status_checks', 'parameters': {
            'required_status_checks': [{'context': 'validate'}, {'context': 'followup-mwe'}]}}]
        pending = self.checks(('validate', 'in_progress', None, '2'), ('deploy', 'completed', 'failure', '1'))
        done = self.checks(('validate', 'completed', 'failure', '1'), ('validate', 'completed', 'success', '3'),
                           ('followup-mwe', 'completed', 'success', '2'))
        with patch('scripts.ci.ingest_benchmark_results.gh_json', side_effect=[rules, pending, done]), \
             patch('scripts.ci.ingest_benchmark_results.time.sleep'):
            self.assertEqual(merge_through_pull_request('ingest/run-1-attempt-1', 'abc', 'Accept'), 'squashed')
        merge = self.calls[-1]
        self.assertIn('sha=abc', merge)
        self.assertIn('merge_method=squash', merge)

    def test_failed_required_check_stops_without_merging(self):
        from scripts.ci.ingest_benchmark_results import wait_for_checks
        failed = self.checks(('validate', 'completed', 'failure', '1'), ('followup-mwe', 'in_progress', None, '1'))
        with patch('scripts.ci.ingest_benchmark_results.gh_json', return_value=failed):
            with self.assertRaisesRegex(RuntimeError, 'validate'):
                wait_for_checks('abc', {'validate', 'followup-mwe'})

    def test_unmergeable_pr_asks_for_a_replay(self):
        from scripts.ci.ingest_benchmark_results import merge_through_pull_request
        listing = 'repos/tensor4all/tenferro-benchmark/pulls?head=tensor4all:b&state=open'
        self.responses = {listing: (0, [{'number': 7}]),
                          'repos/tensor4all/tenferro-benchmark/pulls/7/merge': (1, {}),
                          'repos/tensor4all/tenferro-benchmark/pulls/7': (0, {'merged': False, 'mergeable': False})}
        with patch('scripts.ci.ingest_benchmark_results.required_checks', return_value=set()), \
             patch('scripts.ci.ingest_benchmark_results.gh_json', return_value={'check_runs': []}):
            self.assertIsNone(merge_through_pull_request('b', 'abc', 'Accept'))


class MergeRaceTest(unittest.TestCase):
    """A 405 from the required-checks auto-merge winning the race is the success path."""

    pr = 'repos/tensor4all/tenferro-benchmark/pulls/7'

    def setUp(self):
        self.calls = []
        self.states = [{'merged': True, 'merge_commit_sha': 'squashed'}]
        self.merge_stderr = 'gh: Merge already in progress (HTTP 405)'
        self.read_error = False
        def fake(*args, check=True):
            self.calls.append(args)
            if args[0] == '--method':
                return subprocess.CompletedProcess(args, 1, '', self.merge_stderr)
            if '?' in args[0]:
                return subprocess.CompletedProcess(args, 0, json.dumps([{'number': 7}]), '')
            if self.read_error:
                raise subprocess.CalledProcessError(1, ['gh', 'api', args[0]], '', 'gh: 502 Bad Gateway')
            return subprocess.CompletedProcess(args, 0, json.dumps(self.states.pop(0)), '')
        for target, replacement in (('gh_pull_request', fake), ('required_checks', lambda: set()),
                                    ('gh_json', lambda endpoint: {'check_runs': []})):
            patcher = patch(f'scripts.ci.ingest_benchmark_results.{target}', replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        sleep = patch('scripts.ci.ingest_benchmark_results.time.sleep')
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)
        env = patch.dict('os.environ', {'GITHUB_STEP_SUMMARY': ''})
        env.start()
        self.addCleanup(env.stop)

    def merge(self):
        from scripts.ci.ingest_benchmark_results import merge_through_pull_request
        return merge_through_pull_request('b', 'abc', 'Accept')

    def state_reads(self):
        return [call for call in self.calls if call == (self.pr,)]

    def test_405_that_becomes_merged_is_a_success(self):
        self.assertEqual(self.merge(), 'squashed')
        self.assertEqual(len(self.state_reads()), 1)
        self.sleep.assert_not_called()

    def test_405_that_merges_after_the_first_read_is_a_success(self):
        # The observed race: the read right after the 405 still says merged=false.
        self.states = [{'merged': False, 'mergeable': True}, {'merged': True, 'merge_commit_sha': 'squashed'}]
        self.assertEqual(self.merge(), 'squashed')
        self.assertEqual(len(self.state_reads()), 2)

    def test_405_that_merges_after_more_than_five_reads_is_a_success(self):
        # The reported incident: the merge took >13 min to become visible, so a
        # five-read budget alone would still have failed the job.
        self.states = [{'merged': False, 'mergeable': True}] * 5 + [{'merged': True, 'merge_commit_sha': 'squashed'}]
        self.assertEqual(self.merge(), 'squashed')
        self.assertEqual(len(self.state_reads()), 6)

    def test_405_that_never_becomes_visible_is_pending_not_a_failure(self):
        from scripts.ci.ingest_benchmark_results import MERGE_PENDING, MERGE_POLL_DELAYS
        self.states = [{'merged': False, 'mergeable': True}] * 6
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory)/'summary.md'
            summary.write_text('')
            with contextlib.redirect_stdout(output), \
                    patch.dict('os.environ', {'GITHUB_STEP_SUMMARY': str(summary)}):
                self.assertIs(self.merge(), MERGE_PENDING)
            self.assertIn('Merge pending', summary.read_text())
        self.assertEqual(len(self.state_reads()), 6)
        self.assertEqual(self.sleep.call_count, 5)
        # The budget is bounded and stays far below the 13 min the incident took.
        self.assertEqual(sum(MERGE_POLL_DELAYS), 60)
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], list(MERGE_POLL_DELAYS))
        self.assertIn('Merge pending', output.getvalue())
        self.assertIn('#7', output.getvalue())

    def test_405_with_failing_state_reads_is_pending_not_a_failure(self):
        from scripts.ci.ingest_benchmark_results import MERGE_PENDING, MERGE_POLL_DELAYS
        self.read_error = True
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertIs(self.merge(), MERGE_PENDING)
        self.assertEqual(len(self.state_reads()), 6)
        self.assertEqual(self.sleep.call_count, 5)
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], list(MERGE_POLL_DELAYS))
        self.assertIn('Merge pending', output.getvalue())
        self.assertIn('Last state read failed', output.getvalue())

    def test_405_with_failing_state_reads_still_requests_publication(self):
        # The whole chain: a 405 whose state reads all fail must not raise out of
        # commit_results, so main() still dispatches the publication.
        self.read_error = True
        status, output, publish = self.run_main()
        publish.assert_called_once()
        self.assertEqual(status, 3)
        self.assertIn('could not determine merge state of #7 after HTTP 405', output)

    def test_already_merged_405_polls_like_merge_in_progress(self):
        # The issue names both 405 messages as the success path; "already merged"
        # must reach the same bounded poll instead of one read and a failure.
        self.merge_stderr = 'gh: Pull request tensor4all/tenferro-benchmark#7 was already merged (HTTP 405)'
        self.states = [{'merged': False, 'mergeable': True}, {'merged': True, 'merge_commit_sha': 'squashed'}]
        self.assertEqual(self.merge(), 'squashed')
        self.assertEqual(len(self.state_reads()), 2)

    def run_main(self):
        from scripts.ci import ingest_benchmark_results as driver
        from scripts.ci.tests import test_result_ingestion as fixtures
        fixture = fixtures.IngestionTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        payload = {'result/amd-cpu/cpu/einsum.md': b'validated report'}
        receipt = {'suite_id': 'cpu/einsum', 'status': 'complete', 'case_outcomes': {}, 'missing_suites': []}
        def fake_json(endpoint):
            if '/artifacts?' in endpoint:
                return {'total_count': 1, 'artifacts': [fixture.artifact]}
            if endpoint.endswith(f"runs/{fixture.run['id']}"):
                return fixture.run
            return {'check_runs': []}
        def fake_git(root, *args, check=True):
            stdout = {'diff': 'result/amd-cpu/cpu/einsum.md', 'rev-parse': 'deadbeef'}.get(args[0], '')
            return subprocess.CompletedProcess(args, 0, stdout, '')
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(driver, 'gh_json', fake_json), \
             patch.object(driver, 'download_artifact'), \
             patch.object(driver, 'validate_bundle', return_value=[(receipt, payload)]), \
             patch.object(driver, 'git', fake_git), \
             patch.object(driver, 'plan_updates', return_value=(payload, {'cpu/einsum': 'accepted'})), \
             patch.object(driver, 'request_publication') as publish, \
             patch('sys.argv', ['ingest', '--run-id', str(fixture.run['id']),
                                '--repository-dir', directory]), \
             contextlib.redirect_stdout(output):
            status = driver.main()
        return status, output.getvalue(), publish

    def test_405_that_never_becomes_visible_exits_with_a_distinct_code(self):
        # 405 then OPEN for every attempt: the run must say so with its own code,
        # not a merge failure, and must still request publication.
        self.states = [{'merged': False, 'mergeable': True}] * 6
        status, output, publish = self.run_main()
        self.assertEqual(status, 3)
        self.assertIn('could not determine merge state of #7 after HTTP 405', output)
        publish.assert_called_once()

    def test_other_merge_errors_fail_immediately_without_polling(self):
        self.merge_stderr = 'gh: Protected branch update failed (HTTP 422)'
        self.states = [{'merged': False, 'mergeable': True}]
        with self.assertRaisesRegex(RuntimeError, 'Protected branch'):
            self.merge()
        self.assertEqual(len(self.state_reads()), 1)
        self.sleep.assert_not_called()


class PendingMergeTest(unittest.TestCase):
    """A 405 merge that is landing must not stop the run before publication."""

    def test_pending_merge_ends_the_replay_loop_without_failing(self):
        from scripts.ci import ingest_benchmark_results as driver
        payload = {'result/amd-cpu/cpu/einsum.md': b'validated report'}
        pushes = []
        def fake_git(root, *args, check=True):
            if args[0] == 'push':
                pushes.append(args)
            stdout = {'diff': 'result/amd-cpu/cpu/einsum.md', 'rev-parse': 'deadbeef'}.get(args[0], '')
            return subprocess.CompletedProcess(args, 0, stdout, '')
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(driver, 'git', fake_git), \
             patch.object(driver, 'plan_updates', return_value=(payload, {'cpu/einsum': 'accepted'})), \
             patch.object(driver, 'merge_through_pull_request', return_value=driver.MERGE_PENDING):
            decisions, commit = commit_results(Path(directory), [({}, payload)],
                                               {'run_id': 1, 'run_attempt': 1})
        self.assertEqual((decisions, commit), ({'cpu/einsum': 'accepted'}, driver.MERGE_PENDING))
        # No replay: the landing merge already owns this branch.
        self.assertEqual(len(pushes), 1)


if __name__ == '__main__':
    unittest.main()
