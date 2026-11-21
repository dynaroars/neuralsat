from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.mining.history import retained, restore, influence
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.search.domains.batch import DomainBatch
from .test_pipeline import fixture


class HistoryTests(unittest.TestCase):
    # Validate shortened conflict histories without retaining bounds from dropped decisions.
    def setUp(self):
        # Allocate two root domains and explicit phase histories on GPU.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        _, self.graph, self.inputs, _ = fixture()
        self.settings = replace(DEFAULTS, hidden_mining='biccos')
        cache = BoundCache()
        cache.retain_intervals(propagate(self.graph, self.inputs))
        self.root = DomainBatch.root(self.inputs, torch.zeros(2, device='cuda'), cache, self.settings)
        self.source = self.root.select(torch.tensor([0, 1], device='cuda'))
        for name, value in {'node': [[0, 0], [0, 0]], 'coordinate': [[0, 1], [0, 1]],
                            'point': [[0., 0.], [0., 0.]], 'sign': [[-1., 1.], [-1., 1.]],
                            'score': [[0.1, 0.8], [0.8, 0.1]]}.items():
            self.source.tensors['cache', 'split', name] = torch.tensor(value, device='cuda')

    def test_restore_dropped_intervals(self):
        # Recover root endpoints for dropped splits while applying only retained phase bounds.
        self.source.tensors['cache', 'lower', '0'].fill_(0.)
        self.source.tensors['cache', 'upper', '0'].fill_(0.)
        self.source.tensors['cache', 'slope', ('verification',), 'activation'] = torch.full((2, 1, 3), .7, device='cuda')
        self.source.tensors['cache', 'mining', ('verification',), 'search_generation'] = torch.tensor([[2], [3]], device='cuda')
        keep = torch.tensor([[False, True], [True, False]], device='cuda')
        trial = restore(self.root.select(torch.arange(2, device='cuda')), self.source, keep, ('0',))
        lower, upper = trial.cache.restore('0').lower, trial.cache.restore('0').upper
        self.assertEqual(trial.cache.tensors['mining', ('verification',), 'search_generation'].flatten().tolist(), [2, 3])
        self.assertLess(lower[0, 0].item(), 0.)
        self.assertGreater(upper[0, 0].item(), 0.)
        self.assertEqual(upper[0, 1].item(), 0.)
        self.assertEqual(lower[1, 0].item(), 0.)
        self.assertGreater(upper[1, 1].item(), 0.)
        torch.testing.assert_close(trial.cache.tensors['slope', ('verification',), 'activation'],
                                   self.source.cache.tensors['slope', ('verification',), 'activation'])

    def test_multiplier_and_influence_selection(self):
        # Keep positive-multiplier decisions even when their influence score lies below the quantile.
        self.source.tensors['cache', 'beta', ('verification',), '__activation_splits'] = torch.tensor(
            [[[0.3, 0.]], [[0., 0.]]], device='cuda')
        actual = retained(self.source.cache, 0.5)
        self.assertTrue(torch.equal(actual, torch.tensor([[True, True], [True, False]], device='cuda')))
        self.source.tensors['depth',].fill_(2)
        self.source.tensors['cache', 'split', 'score'][:, 1].zero_()
        influence(self.source, torch.tensor([1., 0.5], device='cuda'), torch.tensor([0., 0.], device='cuda'))
        torch.testing.assert_close(self.source.cache.tensors['split', 'score'][:, 1],
                                   torch.tensor([1., 0.5], device='cuda')+DEFAULTS.conflict_score_bonus)

    def test_multilevel_influence(self):
        # Score every previously unbounded split rather than only the final decision in a filled batch.
        self.source.tensors['cache', 'split', 'score'].zero_()
        influence(self.source, torch.tensor([1., 0.5], device='cuda'), torch.zeros(2, device='cuda'))
        expected = torch.tensor([[1., 1.], [0.5, 0.5]], device='cuda')+DEFAULTS.conflict_score_bonus
        torch.testing.assert_close(self.source.cache.tensors['split', 'score'], expected)

    def test_scalar_history(self):
        # Restore a scalar activation without treating its verification batch as a feature axis.
        for side in ('lower', 'upper'):
            self.root.tensors['cache', side, '0'] = self.root.tensors['cache', side, '0'][:, 0].clone()
        keep = torch.tensor([[True, False], [True, False]], device='cuda')
        trial = restore(self.root.select(torch.arange(2, device='cuda')), self.source, keep, ('0',))
        torch.testing.assert_close(trial.cache.restore('0').lower, torch.zeros(2, device='cuda', dtype=torch.float64))
