import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.ci.check_gpu_run import bundle_run, digest
from scripts.ci.result_ingestion import plan_updates, validate_bundle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from format_gpu_results import build_summary


class SuiteFileResolutionTest(unittest.TestCase):
    def test_a_pod_path_falls_back_to_this_checkout(self):
        from scripts.ci.gpu_ingestion_adapter import repo_suite_file
        resolved = repo_suite_file(
            {'suite_file': '/tmp/actions-runner/x/benchmarks/gpu/linalg_ad_throughput.yaml'},
            'gpu/linalg_ad_throughput')
        self.assertTrue(resolved.is_file())
        self.assertEqual(resolved.name, 'linalg_ad_throughput.yaml')

    def test_an_existing_recorded_path_wins(self):
        from scripts.ci.gpu_ingestion_adapter import repo_suite_file
        existing = Path(__file__).resolve()
        self.assertEqual(repo_suite_file({'suite_file': str(existing)}, 'gpu/dense'), existing)


class SummaryFormatterSelectionTest(unittest.TestCase):
    def test_the_ad_throughput_suite_uses_the_ad_formatter(self):
        from scripts.ci.gpu_ingestion_adapter import AD_SUMMARY_SUITES
        self.assertIn('gpu/linalg_ad_throughput', AD_SUMMARY_SUITES)
        self.assertIn('gpu/linalg_jvp_vjp', AD_SUMMARY_SUITES)
        self.assertIn('gpu/linalg_ad_latency', AD_SUMMARY_SUITES)
        # The dense throughput suite is written by the family formatter.
        self.assertNotIn('gpu/dense_throughput', AD_SUMMARY_SUITES)


class GPUIngestionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root/'data/results/nvidia-gpu/gpu/dense/20261018_000000'
        self.run.mkdir(parents=True)
        self.metadata = {'target_profile': 'nvidia-gpu', 'suite_id': 'gpu/dense',
                         'timestamp': '2026-10-18T00:00:00+00:00',
                         'tenferro_rs': {'commit': 'b'*40},
                         'cuda': {'device_name': 'NVIDIA A100 80GB PCIe'}}
        self.row = {'suite_id': 'gpu/dense', 'problem_id': 'matmul', 'backend': 'tenferro-cuda-trace',
                    'op': 'einsum', 'status': 'ok', 'timing': {'median_ms': 1.0, 'iqr_ms': 0.1, 'timed_runs': 3},
                    'verification': {'status': 'passed'}}
        (self.root/'dense.yaml').write_text('suite_id: gpu/dense\nproblems: [{id: matmul}]\n')
        (self.run/'run.yaml').write_text(yaml.safe_dump(self.metadata))
        (self.run/'records.jsonl').write_text(json.dumps(self.row)+'\n')
        (self.run/'report.md').write_text('Measured report\n')
        (self.run/'report.summary.json').write_text(json.dumps(build_summary([self.row], self.metadata))+'\n')
        self.bundle = self.root/'bundle'
        bundle_run(self.root, '20261018_000000', [Path('dense.yaml')], ['tenferro-cuda-trace'], self.bundle)
        self.source = {'head_sha': 'a'*40, 'run_id': 123, 'run_attempt': 1, 'artifact_id': 456}

    def validate(self):
        return validate_bundle(self.bundle, 'nvidia-gpu', self.source)

    def rewrite_summary(self, change):
        paths = ['result/nvidia-gpu/gpu/dense.summary.json',
                 'data/results/nvidia-gpu/gpu/dense/20261018_000000/report.summary.json']
        publication = json.loads((self.bundle/'publication.json').read_text())
        for relative in paths:
            path = self.bundle/relative
            document = json.loads(path.read_text())
            change(document)
            path.write_text(json.dumps(document)+'\n')
            publication['suites'][0]['files'][relative] = digest(path)
        (self.bundle/'publication.json').write_text(json.dumps(publication))

    def test_real_gpu_contract_is_accepted_without_mutating_bundle(self):
        before = {str(path.relative_to(self.bundle)): path.read_bytes() for path in self.bundle.rglob('*') if path.is_file()}
        validated = self.validate()
        updates, decisions = plan_updates(self.root/'repository', validated)
        self.assertEqual(decisions, {'gpu/dense': 'accepted'})
        self.assertEqual(len(updates), 3)
        self.assertFalse(any(name.startswith('data/') for name in updates))
        self.assertEqual(before, {str(path.relative_to(self.bundle)): path.read_bytes() for path in self.bundle.rglob('*') if path.is_file()})

    def test_redigested_summary_with_forged_value_is_rejected(self):
        self.rewrite_summary(lambda doc: doc['rows'][0].update(median=999))
        with self.assertRaisesRegex(ValueError, 'differs from raw'):
            self.validate()

    def test_consistent_other_a100_model_is_accepted_and_non_a100_rejected(self):
        self.set_model('NVIDIA A100-SXM4-40GB')
        self.validate()
        self.set_model('NVIDIA H100 80GB HBM3')
        with self.assertRaisesRegex(ValueError,'Only NVIDIA A100 results'):
            self.validate()

    def set_model(self, model):
        self.rewrite_summary(lambda doc: doc['hardware'].update(gpu=model))
        relative='data/results/nvidia-gpu/gpu/dense/20261018_000000/run.yaml'
        metadata=yaml.safe_load((self.bundle/relative).read_text())
        metadata['cuda']['device_name']=model
        (self.bundle/relative).write_text(yaml.safe_dump(metadata))
        manifest=json.loads((self.bundle/'publication.json').read_text())
        manifest['suites'][0]['files'][relative]=digest(self.bundle/relative)
        (self.bundle/'publication.json').write_text(json.dumps(manifest))

    def test_nonstandard_hardware_and_conflicting_revision_rejected(self):
        for field, change in [('hardware', lambda doc: doc['hardware'].update(gpu='NVIDIA H100 80GB HBM3')),
                              ('revision', lambda doc: doc.update(tenferro_commit='c'*40))]:
            with self.subTest(field=field):
                original = {path: path.read_bytes() for path in self.bundle.rglob('*') if path.is_file()}
                self.rewrite_summary(change)
                with self.assertRaises(ValueError):
                    self.validate()
                for path, content in original.items():
                    path.write_bytes(content)


class GPUSupersededCarryTest(unittest.TestCase):
    def test_ingesting_a_new_gpu_page_keeps_published_superseded_rows(self):
        import hashlib
        from scripts.ci.result_ingestion import validate_bundle
        fixture = GPUIngestionTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        new_markdown = (
            '# GPU Benchmark Results\n\n'
            'Measured cells: **1**. Unsupported cells: **0**. '
            'Unsupported cells do not count as measured coverage.\n\n'
            '| Case | Layout class | tenferro-cuda-trace | tenferro-cuda-trace launches/op |\n'
            '| --- | --- | ---: | ---: |\n'
            '| matmul | — | 1.000 | 1 |\n\n'
            '## Run metadata\n\n```yaml\nfixture: true\n```\n'
        )
        publication_path = fixture.bundle / 'publication.json'
        publication = json.loads(publication_path.read_text())
        for relative in ('result/nvidia-gpu/gpu/dense.md',
                         'data/results/nvidia-gpu/gpu/dense/20261018_000000/report.md'):
            (fixture.bundle / relative).write_text(new_markdown)
            publication['suites'][0]['files'][relative] = digest(
                fixture.bundle / relative
            )
        publication_path.write_text(json.dumps(publication))
        validated = fixture.validate()
        repo = fixture.root / 'repository'
        summary_path = repo / 'result/nvidia-gpu/gpu/dense.summary.json'
        report_path = repo / 'result/nvidia-gpu/gpu/dense.md'
        summary_path.parent.mkdir(parents=True)
        previous = {
            'schema_version': 1, 'target_profile': 'nvidia-gpu', 'suite_id': 'gpu/dense',
            'timestamp': '2026-10-17T00:00:00+00:00', 'tenferro_commit': 'b'*40,
            'hardware': {'gpu': 'NVIDIA A100 80GB PCIe'}, 'unit': 'ms',
            'rows': [{
                'case': 'matmul_axis0', 'group': 'matmul', 'backend': 'tenferro-cuda-trace',
                'median': 2.0, 'iqr': 0.2, 'status': 'superseded', 'verified': True,
                'reason': 'tenferro-benchmark#626: legacy',
                'superseded_ref': 'tenferro-benchmark#626',
                'replaced_by': ['matmul'],
            }],
        }
        summary_path.write_text(json.dumps(previous, indent=2) + '\n')
        report_path.write_text(
            '# GPU Benchmark Results\n\n'
            'Measured cells: **1**. Unsupported cells: **0**. '
            'Unsupported cells do not count as measured coverage.\n\n'
            '| Case | Layout class | tenferro-cuda-trace |\n'
            '| --- | --- | ---: |\n'
            '| matmul_axis0 † | — | 2.000 (0.200) (superseded) |\n'
            '| matmul | — | 1.000 |\n\n'
            '## Superseded rows\n\n'
            '- `matmul_axis0` (tenferro-benchmark#626): legacy. '
            'Replaced by: `matmul`.\n\n'
            '## Run metadata\n\n```yaml\nfixture: true\n```\n'
        )
        updates, decisions = plan_updates(repo, validated)
        self.assertEqual(decisions, {'gpu/dense': 'accepted'})
        document = json.loads(updates['result/nvidia-gpu/gpu/dense.summary.json'])
        carried = [row for row in document['rows'] if row['case'] == 'matmul_axis0']
        self.assertEqual(len(carried), 1)
        self.assertEqual(carried[0]['status'], 'superseded')
        markdown = updates['result/nvidia-gpu/gpu/dense.md'].decode()
        self.assertIn('Historical cells: **1**', markdown)
        self.assertIn('| matmul_axis0 † | — | 2.000 (0.200) (superseded) | — |', markdown)
        self.assertIn('## Superseded rows', markdown)
        receipt = json.loads(updates['result/nvidia-gpu/gpu/dense.provenance.json'])
        self.assertEqual(
            receipt['files']['result/nvidia-gpu/gpu/dense.summary.json'],
            hashlib.sha256(updates['result/nvidia-gpu/gpu/dense.summary.json']).hexdigest(),
        )
        self.assertEqual(
            receipt['files']['result/nvidia-gpu/gpu/dense.md'],
            hashlib.sha256(updates['result/nvidia-gpu/gpu/dense.md']).hexdigest(),
        )
        for relative, value in updates.items():
            path = repo / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        # Replaying the same accepted bundle still sees a duplicate, not a divergence.
        self.assertEqual(plan_updates(repo, validated), ({}, {'gpu/dense': 'duplicate'}))


if __name__ == '__main__':
    unittest.main()
