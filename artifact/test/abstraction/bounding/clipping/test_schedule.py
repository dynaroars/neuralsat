from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, from_sequential
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.constraints.affine.splits import SplitConstraint
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.bounding.clipping.context import initialize
from neuralsat.abstraction.bounding.clipping.planes import extract
from neuralsat.abstraction.bounding.clipping.schedule import advance, history


class ClippingScheduleTests(unittest.TestCase):
    # Bound clipping work without deleting split constraints from the verification problem.
    def setUp(self):
        # Create signed threshold histories with different occupied lengths and padded rows.
        self.settings = replace(DEFAULTS, clipping='complete')
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        self.tensors = {'node': torch.zeros(3, 4, device=DEFAULTS.device, dtype=torch.long),
                        'coordinate': torch.tensor([[0, 1, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]], device=DEFAULTS.device),
                        'point': torch.tensor([[1., -1., 0., .5], [-.25, 99., 99., 99.], [99., 99., 99., 99.]], **self.options),
                        'sign': torch.tensor([[1., -1., 1., -1.], [1., 0., 0., 0.], [0., 0., 0., 0.]], **self.options)}
        self.cache = BoundCache()

    def test_root_rounds_and_latest_history(self):
        # Exclude root bounds and retain full histories only during the first two descendant rounds.
        advance(self.cache, torch.zeros(3, device=DEFAULTS.device), self.settings)
        self.assertNotIn('clipping_round', self.cache.resources)
        for _ in range(2):
            advance(self.cache, torch.ones(3, device=DEFAULTS.device), self.settings)
            self.assertIs(history(self.tensors, self.cache, self.settings), self.tensors)
        advance(self.cache, torch.ones(3, device=DEFAULTS.device), self.settings)
        selected = history(self.tensors, self.cache, self.settings)
        self.assertEqual(selected['sign'].shape, (3, 1))
        self.assertEqual(selected['sign'].flatten().tolist(), [-1., 1., 0.])
        self.assertEqual(selected['coordinate'][0, 0].item(), 1)
        unlimited = replace(self.settings, clipping_history_rows=None)
        self.assertIs(history(self.tensors, self.cache, unlimited), self.tensors)
        disabled = replace(self.settings, clipping='disabled')
        advance(self.cache, torch.ones(3, device=DEFAULTS.device), disabled)
        self.assertEqual(self.cache.resources['clipping_round'], 3)

    def test_physical_plane_cap_preserves_thresholds_and_full_constraints(self):
        # Reduce actual dual row width while preserving the complete beta constraint and split thresholds.
        model = torch.nn.Sequential(torch.nn.Linear(2, 2)).to(**self.options)
        with torch.no_grad():
            model[0].weight.copy_(torch.eye(2, **self.options))
            model[0].bias.zero_()
        graph = from_sequential(model)
        inputs = {'input': Bounds(torch.full((3, 2), -2., **self.options), torch.full((3, 2), 2., **self.options))}
        initialize(graph, inputs, self.cache, self.settings)
        constraint = SplitConstraint(('0',), {'0': torch.Size((2,))}, self.tensors)
        original = {name: value.clone() for name, value in self.tensors.items()}
        values = propagate(graph, inputs)
        full = extract(graph, values, inputs, (constraint,), self.cache, self.settings, None)
        self.assertEqual(full.bias.shape, (3, 4))
        self.cache.resources['clipping_round'] = 3
        capped = extract(graph, values, inputs, (constraint,), self.cache, self.settings, None)
        self.assertEqual(capped.bias.shape, (3, 1))
        torch.testing.assert_close(capped.wedges['input'][:, 0], torch.tensor([[0., -1.], [1., 0.], [0., 0.]], **self.options))
        torch.testing.assert_close(capped.bias[:, 0], torch.tensor([.5, .25, 0.], **self.options))
        self.assertEqual(constraint.rhs.shape, (3, 4))
        for name, value in original.items():
            torch.testing.assert_close(constraint.tensors[name], value)
