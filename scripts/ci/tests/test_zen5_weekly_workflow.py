"""The legacy HX 470 self-hosted workflow is retired, and PR workflows stay hosted."""
from pathlib import Path
import re
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / '.github/workflows'


HOSTED = re.compile(r'(ubuntu|macos|windows)-[a-z0-9.-]+')


def github_hosted(job) -> bool:
    """A literal GitHub-hosted image: never a self-hosted label, expression,
    runner group or reusable workflow (a self-hosted runner also carries
    self-hosted/linux/x64)."""
    runs_on = job.get('runs-on')
    return 'uses' not in job and isinstance(runs_on, str) and bool(HOSTED.fullmatch(runs_on))


def load(path):
    doc = yaml.safe_load(path.read_text())
    # PyYAML reads the bare `on:` key as the boolean True.
    doc['on'] = doc.pop(True, doc.get('on'))
    return doc


class Zen5WeeklyWorkflowRetirementTest(unittest.TestCase):
    def test_legacy_hx470_workflow_is_removed_and_evo2_is_maintained(self):
        self.assertFalse((WORKFLOWS / 'benchmark-weekly-zen5-cpu.yml').exists())
        doc = yaml.safe_load((ROOT / 'benchmarks/profiles.yaml').read_text())
        self.assertEqual(doc['maintained'], ['evo2-zen5-16c'])
        self.assertIn('ryzen-9955hx-cpu', doc['optional'])
        self.assertIn('zen5-cpu', doc['optional'])
        for path in WORKFLOWS.glob('*.yml'):
            wf = load(path)
            for name, job in wf.get('jobs', {}).items():
                runs_on = job.get('runs-on')
                labels = runs_on if isinstance(runs_on, list) else [runs_on]
                with self.subTest(workflow=path.name, job=name):
                    self.assertNotIn('zen5-cpu', labels)

    def test_pr_workflows_stay_on_github_hosted_runners(self):
        for path in WORKFLOWS.glob('*.yml'):
            doc = load(path)
            triggers = doc['on'] if isinstance(doc['on'], (dict, list)) else [doc['on']]
            if not {'pull_request', 'pull_request_target'} & set(triggers):
                continue
            for name, job in doc.get('jobs', {}).items():
                with self.subTest(workflow=path.name, job=name):
                    self.assertTrue(github_hosted(job), job.get('runs-on'))

    def test_the_host_runner_check_rejects_a_bare_self_hosted_pr_job(self):
        for job in ({'runs-on': ['self-hosted', 'linux', 'x64']}, {'runs-on': 'self-hosted'},
                    {'runs-on': '${{ inputs.runner }}'}, {'runs-on': {'group': 'runpod-tenferro'}},
                    {'uses': './.github/workflows/self-hosted-job.yml'}):
            self.assertFalse(github_hosted(job), job)
        self.assertTrue(github_hosted({'runs-on': 'ubuntu-latest'}))


class PublishBySuiteTest(unittest.TestCase):
    """What the workflow's `--publish` call got wrong: one call per suite."""

    def setUp(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        import publish_suite_runs
        self.module = publish_suite_runs

    def test_a_mixed_collection_is_published_one_suite_at_a_time(self):
        runs = [ROOT / f'data/results/zen5-cpu/cpu/{suite}/{stamp}' for suite, stamp in (
            ('einsum', '1'), ('fft', '2'), ('einsum', '3'), ('public_api', '4'), ('einsum', '5'))]
        calls = []

        def publish(selection):
            calls.append(list(selection))
            return []

        self.module.publish_by_suite(runs, publish=publish, suite_of=lambda run: 'cpu/' + run.parent.name)
        for selection in calls:
            self.assertEqual(len({run.parent.name for run in selection}), 1, selection)
        self.assertEqual([[run.name for run in selection] for selection in calls],
                         [['1', '3', '5'], ['2'], ['4']])

    def test_the_real_publish_refuses_what_the_grouping_avoids(self):
        import regenerate_report_summaries as regen
        einsum = sorted((ROOT / 'data/results/zen5-cpu/cpu/einsum').glob('*'))
        fft = sorted((ROOT / 'data/results/zen5-cpu/cpu/fft').glob('*'))
        if not einsum or not fft:
            self.skipTest('no tracked zen5-cpu runs')
        with tempfile.TemporaryDirectory() as work:
            with self.assertRaisesRegex(regen.PublishError, 'select runs of one suite'):
                regen.render_pages([einsum[-1], fft[-1]], Path(work), ROOT)

    def test_a_run_selected_twice_is_an_error(self):
        run = ROOT / 'data/results/zen5-cpu/cpu/fft/x'
        with self.assertRaises(self.module.regen.PublishError):
            self.module.group_by_suite([run, run], suite_of=lambda _: 'cpu/fft')

if __name__ == '__main__':
    unittest.main()
