"""Small CPU execution of CUDA reference fixtures; GPU correctness is separate."""
import unittest
from scripts.gpu_perf_issue_references import fixture


class ReferenceFixtureTest(unittest.TestCase):
    def test_fixtures_and_oracles(self):
        import torch
        definitions = [
            ('prepared_decode', dict(in_=7, out=5, len=3), 'f32', (3,5)),
            ('standard_batched_matmul', dict(n=3, batch=2), 'f64', (2,3,3)),
            ('linalg_readback_latency', dict(n=4, op='solve'), 'f64', (4,1)),
            ('linalg_readback_latency', dict(n=4, op='qr'), 'f64', (4,4)),
            ('high_rank_permute', dict(rank=5, dim=2), 'f64', (2,2,2,2,2)),
            ('cutensor_workspace_borrow', dict(n=4), 'f64', (4,4)),
            ('cutensor_workspace_borrow', dict(n=4), 'c64', (4,4)),
            ('cutensor_workspace_retention', dict(shapes=[3, 4]), 'f64', (4,4)),
            ('cutensor_workspace_retention', dict(shapes=[3, 4]), 'c64', (4,4)),
            ('axpby_read_into_accum', dict(n=16, alpha=0.5, beta=1.0), 'f64', (16,)),
            ('gather_single_axis', dict(shape=[8, 4], axis=0), 'f64', (4,4)),
            ('gather_single_axis', dict(shape=[8, 4], axis=1), 'f64', (8,2)),
        ]
        for kind, params, dtype, shape in definitions:
            with self.subTest(kind=kind, dtype=dtype, params=params):
                if 'in_' in params:
                    params['in'] = params.pop('in_')
                op, check, retained_bytes = fixture(dict(kind=kind, dtype=dtype, params=params), 'cpu')
                out = op()
                check(out)
                if isinstance(out, torch.Tensor):
                    self.assertEqual(tuple(out.shape), shape)
                    self.assertEqual(out.numel()*out.element_size(), retained_bytes)
                    with self.assertRaises(AssertionError):
                        check(out + 1)
                else:
                    self.assertEqual(tuple(out[0].shape), shape)
                    self.assertEqual(sum(t.numel()*t.element_size() for t in out), retained_bytes)
                    with self.assertRaises(AssertionError):
                        check((out[0]+1, out[1]))

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            fixture(dict(kind='missing', params={}), 'cpu')
