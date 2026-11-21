from dataclasses import replace
from unittest.mock import patch
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds, from_sequential
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.constraints.domains.box import BoxDomain
from neuralsat.abstraction.bounding.clipping.context import initialize
from neuralsat.abstraction.bounding.clipping.capture import begin
from neuralsat.abstraction.bounding.intervals.refinement import refine
from neuralsat.abstraction.bounding.intervals.initial import evaluate


class StrongerDomain(BoxDomain):
    # Represent an unregistered stronger support implementation for provenance rejection.
    pass


class RootCaptureTests(unittest.TestCase):
    # Reuse root CROWN certificates without adding bound passes or importing conditional premises.
    def setUp(self):
        # Build a shared absolute-value graph whose second preactivation improves under CROWN.
        self.settings = replace(DEFAULTS, clipping='complete', optimize_intermediate=False)
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        model = torch.nn.Sequential(torch.nn.Linear(1, 2), torch.nn.ReLU(), torch.nn.Linear(2, 1), torch.nn.ReLU()).to(**self.options)
        with torch.no_grad():
            model[0].weight.copy_(torch.tensor([[1.], [-1.]], **self.options))
            model[0].bias.zero_()
            model[2].weight.fill_(1.)
            model[2].bias.fill_(-.5)
        self.graph = from_sequential(model)
        self.inputs = {'input': Bounds(-torch.ones(2, 1, **self.options), torch.ones(2, 1, **self.options))}
        self.cache = BoundCache()
        initialize(self.graph, self.inputs, self.cache, self.settings)
        self.bank = self.cache.resources['clipping_planes']

    def test_shared_capture_has_no_duplicate_bound_work(self):
        # Publish shared rows once and retain stronger recursive root intervals for future lazy rows.
        with patch('neuralsat.abstraction.bounding.intervals.refinement.initial_bound', wraps=evaluate) as measured:
            refine(self.graph, self.inputs, replace(self.settings, clipping='disabled'), cache=BoundCache())
            baseline = measured.call_count
        with patch('neuralsat.abstraction.bounding.intervals.refinement.initial_bound', wraps=evaluate) as measured:
            refine(self.graph, self.inputs, self.settings, cache=self.cache)
            self.assertEqual(measured.call_count, baseline)
        self.assertTrue(self.bank.indices)
        self.assertEqual({key[0] for key in self.bank.indices}, {0})
        torch.testing.assert_close(self.bank.values['2'].upper, torch.full((2, 1), .5, **self.options))
        roots = torch.tensor([1, 0], device=DEFAULTS.device)
        positions = torch.zeros(2, 1, device=DEFAULTS.device, dtype=torch.long)
        with patch('neuralsat.abstraction.bounding.clipping.bank.backward', side_effect=AssertionError('Duplicate CROWN')):
            planes, ready = self.bank.gather('2', roots, positions, self.settings)
        self.assertTrue(ready.all())
        for coordinate in (-1., -.25, 0., .5, 1.):
            exact = abs(coordinate)-.5
            result = planes.wedges['input'].sum(-1)*coordinate+planes.bias
            self.assertTrue((result[:, 0] <= exact+DEFAULTS.test_tolerance).all())
            self.assertTrue((result[:, 1] <= -exact+DEFAULTS.test_tolerance).all())
        self.cache.tensors['upper', '2'].fill_(9.)
        torch.testing.assert_close(self.bank.values['2'].upper, torch.full((2, 1), .5, **self.options))
        self.assertIsNone(begin(self.graph, self.inputs, self.cache, self.settings, (), None))

    def test_distinct_roots_keep_distinct_planes(self):
        # Preserve separate affine forms for different original boxes through reordered gathers.
        inputs = {'input': Bounds(torch.tensor([[-1.], [0.]], **self.options), torch.ones(2, 1, **self.options))}
        cache = BoundCache()
        initialize(self.graph, inputs, cache, self.settings)
        bank = cache.resources['clipping_planes']
        refine(self.graph, inputs, self.settings, cache=cache)
        self.assertEqual({key[0] for key in bank.indices}, {0, 1})
        roots = torch.tensor([1, 0], device=DEFAULTS.device)
        positions = torch.zeros(2, 1, device=DEFAULTS.device, dtype=torch.long)
        with patch('neuralsat.abstraction.bounding.clipping.bank.backward', side_effect=AssertionError('Duplicate CROWN')):
            planes, ready = bank.gather('2', roots, positions, self.settings)
        self.assertTrue(ready.all())
        self.assertEqual(planes.wedges['input'][0, 0, 0].item(), 1.)
        self.assertEqual(planes.wedges['input'][1, 0, 0].item(), 0.)

    def test_alias_subset_refreshes_canonical_lazy_bounds(self):
        # Capture a noncanonical root and reuse its refined snapshot for an uncached downstream plane.
        subset = {'input': self.inputs['input'].select(torch.tensor([1], device=DEFAULTS.device))}
        cache = BoundCache({('root_id',): torch.tensor([1], device=DEFAULTS.device)}, self.cache.resources)
        refine(self.graph, subset, replace(self.settings, clipping_cache_bytes=1), cache=cache)
        self.assertEqual(self.bank.captured, {0})
        self.assertFalse(self.bank.indices)
        torch.testing.assert_close(self.bank.values['2'].upper, torch.full((2, 1), .5, **self.options))
        roots = torch.tensor([1], device=DEFAULTS.device)
        positions = torch.zeros(1, 1, device=DEFAULTS.device, dtype=torch.long)
        planes, ready = self.bank.gather('3', roots, positions, self.settings)
        self.assertTrue(ready.all())
        lower = planes.bias+self.inputs['input'].select(roots).minimum(planes.wedges['input'])
        torch.testing.assert_close(-lower[:, 1], torch.full((1,), .5, **self.options))

    def test_scope_guards_reject_conditional_sources(self):
        # Reject inherited bounds, mining state, split premises, altered boxes, and stronger domains.
        self.assertIsNotNone(begin(self.graph, self.inputs, self.cache, self.settings, (), None))
        for key in (('lower', '0'), ('refined',), ('clip_cover',), ('mining', 'scope'), ('beta', 'goal')):
            cache = BoundCache(dict(self.cache.tensors), self.cache.resources)
            cache.tensors[key] = torch.ones(2, 1, **self.options)
            self.assertIsNone(begin(self.graph, self.inputs, cache, self.settings, (), None))
        cache = BoundCache(dict(self.cache.tensors), self.cache.resources)
        cache.tensors['split', 'sign'] = torch.ones(2, 1, **self.options)
        self.assertIsNone(begin(self.graph, self.inputs, cache, self.settings, (), None))
        self.assertIsNone(begin(self.graph, self.inputs, self.cache, self.settings, (object(),), None))
        self.assertIsNone(begin(self.graph, self.inputs, self.cache, self.settings, (), StrongerDomain()))
        narrowed = {'input': Bounds(torch.zeros(2, 1, **self.options), torch.ones(2, 1, **self.options))}
        self.assertIsNone(begin(self.graph, narrowed, self.cache, self.settings, (), None))

    def test_capacity_preserves_interval_publication(self):
        # Keep unconditional recursive intervals even when no affine row fits the memory budget.
        settings = replace(self.settings, clipping_cache_bytes=1)
        refine(self.graph, self.inputs, settings, cache=self.cache)
        self.assertFalse(self.bank.indices)
        self.assertEqual(self.bank.bytes, 0)
        torch.testing.assert_close(self.bank.values['2'].upper, torch.full((2, 1), .5, **self.options))
