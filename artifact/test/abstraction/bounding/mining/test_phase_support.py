from dataclasses import replace
import unittest
import torch
from neuralsat.common.budget import Budget
from neuralsat.abstraction.bounding.mining.inference import strengthen
from .test_root_proof import fixture


class PhaseSupportTests(unittest.TestCase):
    # Preserve transient phase support when ordinary history proposals follow a completed bound pass.
    def test_ordinary_recheck_uses_postactivation_multiplier(self):
        # Retain x from its equality multiplier even though both ordinary sign multipliers are zero.
        pool, _, source = fixture((0., 1.), direct=True)
        pool.settings = replace(pool.settings, conflict_proof='recheck', conflict_drop_quantile=.5)
        pool.names, pool.round = ('input',), 0
        source.tensors = {key: value for key, value in source.tensors.items() if key[:2] != ('cache', 'beta')}
        source.tensors['cache', 'split', 'score'] = torch.tensor([[1., 2.]], device='cuda')
        cache = source.cache
        cache.resources['split_support'] = {'phase': torch.tensor([[0, 0, 1, 1]], device='cuda')}
        cache.tensors['beta', ('fresh',), 'phase'] = torch.tensor([[[1., 0., 0., 0.]]], device='cuda')
        source.retain(cache)
        self.assertFalse(source.cache.resources)
        recorder = RecordingProblem()
        strengthen(pool, recorder, source, torch.tensor([True], device='cuda'),
                   source.tensors['bound',], source.tensors['bound',], Budget(None), supplied_cache=cache)
        self.assertEqual(len(recorder.signs), 1)
        self.assertEqual(recorder.signs[0].tolist(), [[1., 0.]])


class RecordingProblem:
    # Record candidate histories without relying on any outcome from an artificial proof problem.
    def __init__(self):
        # Retain the proposed decision signs for the support regression.
        self.signs = []

    def bound(self, inputs, settings, budget, cache):
        # Leave proposals unresolved while recording exactly which assumptions were retained.
        self.signs.append(cache.tensors['split', 'sign'].clone())
        return None, None, torch.ones(next(iter(inputs.values())).lower.shape[0], device='cuda', dtype=torch.bool), None
