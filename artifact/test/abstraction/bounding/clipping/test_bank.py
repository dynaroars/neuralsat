from dataclasses import replace
from unittest.mock import patch
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, from_sequential
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.bounding.clipping.bank import PlaneBank
from neuralsat.abstraction.bounding.clipping.context import initialize
from neuralsat.abstraction.bounding.clipping.prepare import prepare
from neuralsat.abstraction.bounding.clipping.selection import coordinates
from neuralsat.abstraction.bounding.propagation.crown import backward
from neuralsat.abstraction.constraints.affine.splits import SplitConstraint
from neuralsat.abstraction.constraints.domains.box import BoxDomain
from neuralsat.search.domains.batch import DomainBatch


class PlaneBankTests(unittest.TestCase):
    # Check unconditional plane reuse, root identity, and bounded persistent storage.
    def setUp(self):
        # Build a nonlinear scalar graph on two distinct original root boxes.
        self.settings = replace(DEFAULTS, clipping='complete', clipping_intermediate=True, clipping_topk=1)
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        model = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Linear(1, 1)).to(**self.options)
        with torch.no_grad():
            model[1].weight.fill_(2)
            model[1].bias.fill_(1)
        self.graph = from_sequential(model)
        self.inputs = {'input': Bounds(torch.tensor([[-1.], [1.]], **self.options),
                                       torch.tensor([[1.], [3.]], **self.options))}
        self.cache = BoundCache()
        initialize(self.graph, self.inputs, self.cache, self.settings)
        self.bank = self.cache.resources['clipping_planes']

    def test_reuse_reordered_original_roots(self):
        # Reuse root-only planes across reordered descendants despite narrowed inherited intervals.
        roots = torch.tensor([1, 0, 1], device=DEFAULTS.device)
        positions = torch.zeros(3, 1, device=DEFAULTS.device, dtype=torch.long)
        with patch('neuralsat.abstraction.bounding.clipping.bank.backward', wraps=backward) as call:
            planes, ready = self.bank.gather('1', roots, positions, self.settings)
            count = call.call_count
            repeated, _ = self.bank.gather('1', roots[[1, 2, 0]], positions, self.settings)
            self.assertEqual(call.call_count, count)
        self.assertTrue(ready.all())
        torch.testing.assert_close(planes.bias[[1, 2, 0]], repeated.bias)
        for value in (-1., 0., 1.):
            point = torch.tensor([[2.], [value], [3.]], **self.options)
            expected = 2*point.relu()+1
            actual = (planes.wedges['input']*point[:, None]).sum(-1)+planes.bias
            self.assertTrue((actual[:, :1] <= expected+DEFAULTS.test_tolerance).all())
            self.assertTrue((actual[:, 1:] <= -expected+DEFAULTS.test_tolerance).all())
        self.inputs['input'].lower.fill_(0)
        self.assertEqual(self.bank.inputs['input'].lower[0].item(), -1)

    def test_resource_stays_outside_queue(self):
        # Queue only root identities while sharing the immutable bank through task resources.
        batch = DomainBatch.root(self.inputs, torch.zeros(2, **self.options), self.cache, self.settings)
        selected = batch.select(torch.tensor([1, 0, 1], device=DEFAULTS.device))
        self.assertEqual(selected.cache.tensors['root_id',].tolist(), [1, 0, 1])
        self.assertFalse(selected.cache.resources)
        with self.assertRaises(ValueError):
            initialize(self.graph, selected.inputs, selected.cache, self.settings)
        selected_cache = selected.cache
        selected_cache.resources = self.cache.resources
        initialize(self.graph, selected.inputs, selected_cache, self.settings)
        self.assertIs(selected_cache.resources['clipping_planes'], self.bank)

    def test_identical_boxes_share_planes_not_case_ids(self):
        # Reuse one unconditional plane while retaining each specification's original queued root identity.
        source = self.inputs['input']
        inputs = {'input': Bounds(source.lower[:1].expand(3, -1), source.upper[:1].expand(3, -1))}
        cache = BoundCache()
        initialize(self.graph, inputs, cache, self.settings)
        bank = cache.resources['clipping_planes']
        positions = torch.zeros(3, 1, device=DEFAULTS.device, dtype=torch.long)
        with patch('neuralsat.abstraction.bounding.clipping.bank.backward', wraps=backward) as call:
            planes, ready = bank.gather('1', cache.tensors['root_id',], positions, self.settings)
            self.assertEqual(call.call_count, 1)
        self.assertEqual(cache.tensors['root_id',].tolist(), [0, 1, 2])
        self.assertTrue(ready.all())
        self.assertEqual(len(bank.indices), 1)
        torch.testing.assert_close(planes.bias, planes.bias[:1].expand_as(planes.bias))

    def test_capacity_drops_unavailable_rows(self):
        # Leave missing planes inactive instead of treating their zero placeholders as certificates.
        settings = replace(self.settings, clipping_cache_bytes=1)
        planes, ready = self.bank.gather('1', torch.tensor([0], device=DEFAULTS.device),
                                        torch.zeros(1, 1, dtype=torch.long, device=DEFAULTS.device), settings)
        self.assertFalse(ready.any())
        self.assertEqual(self.bank.bytes, 0)
        self.assertEqual(planes.bias.abs().sum().item(), 0)

    def test_topk_is_per_row(self):
        # Rank objective-sensitive unstable coordinates independently for every subproblem.
        bounds = Bounds(torch.full((2, 3), -1., **self.options), torch.ones(2, 3, **self.options))
        cache = BoundCache({('wedge', ('verification',), 'activation'):
                            torch.tensor([[[-1., -3., -2.]], [[-5., -2., -1.]]], **self.options)})
        positions, active = coordinates('activation', bounds, cache, self.settings)
        self.assertEqual(positions.tolist(), [[1], [0]])
        self.assertTrue(active.all())

    def test_final_support_is_explicit(self):
        # Use clipped support only for intermediate bounds unless final support is requested.
        tensors = {'node': torch.zeros(2, 1, dtype=torch.long, device=DEFAULTS.device),
                   'coordinate': torch.zeros(2, 1, dtype=torch.long, device=DEFAULTS.device),
                   'point': torch.full((2, 1), 2., **self.options), 'sign': torch.ones(2, 1, **self.options)}
        split = SplitConstraint(('1',), {'1': torch.Size((1,))}, tensors)
        base = BoxDomain()
        _, support = prepare(self.graph, self.inputs, self.cache, self.settings, (split,), base)
        self.assertIs(support, base)
        _, support = prepare(self.graph, self.inputs, self.cache,
                             replace(self.settings, clipping_final_support=True), (split,), base)
        self.assertIs(support.base, base)
