from dataclasses import replace
import unittest
from unittest.mock import patch
import torch
from neuralsat.abstraction import Bounds, refine
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.bounding.intervals.initial import evaluate
from neuralsat.abstraction.bounding.providers.selection import requests
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from artifact.test.abstraction.bounding.providers import test_joint


class RefinementTests(unittest.TestCase):
    # Check identical-box root sharing and selective intermediate objectives against independent refinement.
    def setUp(self):
        # Reuse a deterministic multilayer GPU fixture with identical batched input boxes.
        self.fixture = test_joint.JointTests()
        self.fixture.setUp()
        self.settings = replace(self.fixture.settings, intermediate_iterations=0, refine_children=False)

    def test_shared_matches_independent_and_cache(self):
        # Share unoptimized identical roots while preserving independent interval values and full batch caches.
        fixture, cache = self.fixture, BoundCache()
        with patch('neuralsat.abstraction.bounding.intervals.refinement.initial_bound', wraps=evaluate) as called:
            shared = refine(fixture.graph, fixture.inputs, self.settings, cache=cache)
        self.assertTrue(called.call_args_list)
        self.assertTrue(all(next(iter(call.args[1].values())).lower.shape[0] == 1 for call in called.call_args_list))
        separate = refine(fixture.graph, fixture.inputs, replace(self.settings, refine_children=True))
        for name in shared:
            torch.testing.assert_close(shared[name].lower, separate[name].lower)
            torch.testing.assert_close(shared[name].upper, separate[name].upper)
            self.assertEqual(cache.tensors['lower', name].shape[0], 2)
        with patch('neuralsat.abstraction.bounding.intervals.refinement.initial_bound', wraps=evaluate) as called:
            inherited = refine(fixture.graph, fixture.inputs, self.settings, cache=cache)
        called.assert_not_called()
        for name in shared:
            torch.testing.assert_close(inherited[name].lower, shared[name].lower)
            torch.testing.assert_close(inherited[name].upper, shared[name].upper)

    def test_preserve_infeasible_rows(self):
        # Preserve each inherited infeasibility flag without broadcasting the first row across the batch.
        fixture = self.fixture
        for flags in ((True, False), (False, True)):
            cache = BoundCache({('infeasible',): torch.tensor(flags, device='cuda')})
            refine(fixture.graph, fixture.inputs, self.settings, cache=cache)
            self.assertEqual(cache.tensors['infeasible',].tolist(), list(flags))

    def test_only_requested_coordinates(self):
        # Allocate root identity rows only for coordinates requested by registered consumer operators.
        fixture = self.fixture
        values = propagate(fixture.graph, fixture.inputs)
        selected = requests(fixture.graph, values)
        expected = sum(indices.numel() for indices in selected.values())*2
        with patch('neuralsat.abstraction.bounding.intervals.refinement.initial_bound', wraps=evaluate) as called:
            refine(fixture.graph, fixture.inputs, self.settings)
        observed = sum(next(iter(call.args[2].values())).shape[1] for call in called.call_args_list)
        self.assertEqual(observed, expected)
