from types import SimpleNamespace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.abstraction.bounding.mining.observation import collect, candidates


class ObservationTests(unittest.TestCase):
    # Preserve exact root scope and objective alignment through batched host observation.
    def setUp(self):
        # Build repeated root identities with valid, unsupported, and padded phase histories.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        device = DEFAULTS.device
        lower = torch.tensor([[-1., -1.], [-2., -2.]], device=device, dtype=torch.float64)
        scalar = torch.tensor([-3., -4.], device=device, dtype=torch.float64)
        inputs = {'x': Bounds(lower, -lower), 'y': Bounds(scalar, -scalar)}
        root = DomainBatch.root(inputs, torch.zeros(2, device=device), BoundCache(), DEFAULTS)
        self.batch = root.select(torch.tensor([1, 0, 1, 0, 1, 0, 1, 0], device=device))
        node = torch.zeros(8, 2, device=device, dtype=torch.long)
        node[4, 0], node[6], node[7, 0] = 1, 999, -1
        sign = torch.tensor([[1., 0.], [-1., 0.], [1., 0.], [1., 0.],
                             [1., 0.], [.5, 0.], [0., 0.], [1., 0.]], device=device)
        point = torch.zeros_like(sign)
        point[3, 0], point[6] = .25, torch.nan
        values = {'node': node, 'sign': sign, 'point': point,
                  'coordinate': torch.zeros_like(node)}
        for name, value in values.items():
            self.batch.tensors['cache', 'split', name] = value
        self.batch.tensors['input_lower', 'y'][2] += .125
        self.precise = 1.+2.**-40
        first = torch.full((8, 2), self.precise, device=device, dtype=torch.float64)
        second = first.clone()
        second[0, 0] = torch.nan
        self.batch.tensors['cache', 'certified', ('verification',)] = first
        self.batch.tensors['cache', 'certified', ('predicate', 'other', 0)] = second
        self.batch.tensors['cache', 'certified', ('intermediate', 'node')] = first
        self.pool = SimpleNamespace(enabled=True, inputs=inputs, names=('known', 'unsupported'), phases={'known': 7})
        self.selected = torch.ones(8, device=device, dtype=torch.bool)

    def test_scope_precision_and_objective_alignment(self):
        # Transfer matching roots only and reject nonfinite certificates independently per objective.
        observations = collect(self.pool, self.batch, self.selected)
        self.assertEqual(observations.identities.tolist(), [1, 0, 1])
        self.assertEqual(observations.histories.device.type, 'cpu')
        self.assertEqual(observations.certificates[('verification',)].dtype, torch.float64)
        self.assertEqual(observations.certificates[('verification',)][0, 0].item(), self.precise)
        result = candidates(observations)
        self.assertIn((1, ('verification',), ((7, 0, -1),)), result)
        self.assertNotIn((1, ('predicate', 'other', 0), ((7, 0, -1),)), result)
        self.assertIn((0, ('predicate', 'other', 0), ((7, 0, 1),)), result)
        self.assertIn((1, ('verification',), ()), result)
        self.assertFalse(any(key[1][0] == 'intermediate' for key in result))

    def test_unselected_and_invalid_signs(self):
        # Reject invalid occupied phase signs while ignoring arbitrary padding and unselected domains.
        self.selected.zero_()
        self.assertIsNone(collect(self.pool, self.batch, self.selected))
        self.selected[5] = True
        for value in (.5, 2., torch.nan, torch.inf):
            self.batch.tensors['cache', 'split', 'sign'][5, 0] = value
            self.assertIsNone(collect(self.pool, self.batch, self.selected))

    def test_empty_history_without_phase_operators(self):
        # Preserve valid whole-root certificates even when there are no binary-phase operators.
        self.pool.names, self.pool.phases = (), {}
        self.selected.zero_()
        self.selected[6] = True
        observations = collect(self.pool, self.batch, self.selected)
        self.assertEqual(observations.identities.tolist(), [1])
        self.assertIn((1, ('verification',), ()), candidates(observations))

    def test_empty_batch(self):
        # Skip an empty selected batch before attempting feature-axis reshapes.
        empty = self.batch.select(torch.empty(0, device=DEFAULTS.device, dtype=torch.long))
        self.assertIsNone(collect(self.pool, empty, torch.empty(0, device=DEFAULTS.device, dtype=torch.bool)))
