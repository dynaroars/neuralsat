from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.abstraction import Bounds, from_sequential
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.constraints.affine.base import Constraint
from neuralsat.abstraction.constraints.affine.nodes import NodeConstraint
from neuralsat.abstraction.constraints.affine.splits import SplitConstraint
from neuralsat.abstraction.bounding.clipping.prepare import prepare


class PrepareTests(unittest.TestCase):
    # Exercise clipping integration with heterogeneous histories and shared abstraction caches.
    def setUp(self):
        # Build a deterministic affine graph with separate positive and negative split batches.
        self.device = DEFAULTS.device
        self.settings = replace(DEFAULTS, clipping='complete', clipping_chunk_size=1)
        model = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.ReLU()).to(self.device)
        with torch.no_grad():
            model[0].weight.fill_(1)
            model[0].bias.zero_()
        self.graph = from_sequential(model)
        lower = torch.full((2, 2), -1., device=self.device)
        self.inputs = {'input': Bounds(lower, -lower)}

    def test_split_direction_and_cache(self):
        # Retain opposite split regions and persist clipped endpoints for queued children.
        tensors = {'node': torch.zeros(2, 1, dtype=torch.long, device=self.device),
                   'coordinate': torch.zeros(2, 1, dtype=torch.long, device=self.device),
                   'point': torch.tensor([[-1.], [1.]], device=self.device),
                   'sign': torch.tensor([[1.], [-1.]], device=self.device)}
        split = SplitConstraint(('0',), {'0': torch.Size((1,))}, tensors)
        cache = BoundCache()
        clipped, _ = prepare(self.graph, self.inputs, cache, self.settings, (split,))
        torch.testing.assert_close(clipped['input'].upper[0], torch.zeros(2, device=self.device))
        torch.testing.assert_close(clipped['input'].lower[1], torch.zeros(2, device=self.device))
        torch.testing.assert_close(cache.tensors['upper', 'input'], clipped['input'].upper)
        torch.testing.assert_close(cache.tensors['lower', 'input'], clipped['input'].lower)
        self.assertFalse(bool(cache.tensors['infeasible',].any()))
        batch = DomainBatch.root(self.inputs, torch.zeros(2, device=self.device), cache, self.settings)
        selected = batch.select(torch.tensor([1, 0, 1], device=self.device))
        torch.testing.assert_close(selected.inputs['input'].lower, clipped['input'].lower[[1, 0, 1]])
        torch.testing.assert_close(selected.inputs['input'].upper, clipped['input'].upper[[1, 0, 1]])

    def test_scoped_constraints_do_not_intersect(self):
        # Ignore objective-specific inequalities rather than intersecting mutually exclusive branches.
        constraint = NodeConstraint('scoped', 'input', self.inputs['input'].lower, sign=1,
                                    scope=torch.eye(2, device=self.device))
        clipped, domain = prepare(self.graph, self.inputs, BoundCache(), self.settings, (constraint,))
        self.assertIs(clipped, self.inputs)
        self.assertIsNone(domain)

    def test_intermediate_diagonal_tightening(self):
        # Tighten a diagonal affine preactivation when coordinate box clipping cannot improve endpoints.
        coefficients = torch.ones(2, 1, 2, device=self.device)
        constraint = Constraint('diagonal', {'input': coefficients}, torch.zeros(2, 1, device=self.device))
        cache = BoundCache()
        settings = replace(self.settings, clipping_intermediate=True)
        clipped, _ = prepare(self.graph, self.inputs, cache, settings, (constraint,))
        torch.testing.assert_close(clipped['input'].upper, self.inputs['input'].upper)
        torch.testing.assert_close(cache.tensors['upper', '0'], torch.zeros(2, 1, device=self.device))

    def test_intermediate_only_preserves_input_box(self):
        # Tighten a selected preactivation without publishing input or final support restrictions.
        coefficients = torch.zeros(2, 1, 2, device=self.device)
        coefficients[..., 0] = 1
        constraint = Constraint('axis', {'input': coefficients}, -torch.ones(2, 1, device=self.device))
        cache = BoundCache()
        settings = replace(self.settings, clipping_inputs=False, clipping_intermediate=True)
        inputs, domain = prepare(self.graph, self.inputs, cache, settings, (constraint,))
        self.assertIs(inputs, self.inputs)
        torch.testing.assert_close(cache.tensors['upper', 'input'], inputs['input'].upper)
        torch.testing.assert_close(cache.tensors['upper', '0'], torch.zeros(2, 1, device=self.device))
        torch.testing.assert_close(domain.minimum({'input': -coefficients}, inputs),
                                   -torch.ones(2, 1, device=self.device))

    def test_intermediate_only_retains_partial_inheritance(self):
        # Restore both rows when the cache supplies only a lower or only an upper endpoint.
        constraint = Constraint('diagonal', {'input': torch.ones(2, 1, 2, device=self.device)},
                                torch.ones(2, 1, device=self.device))
        settings = replace(self.settings, clipping_inputs=False, clipping_intermediate=True)
        for side, endpoint in (('lower', -0.25), ('upper', 0.25)):
            with self.subTest(side=side):
                value = torch.full((2, 1), endpoint, device=self.device)
                cache = BoundCache({(side, '0'): value})
                prepare(self.graph, self.inputs, cache, settings, (constraint,))
                torch.testing.assert_close(cache.tensors[side, '0'], value)

    def test_inherited_bounds_not_clipping_premises(self):
        # Preserve inherited strength without using narrowed cache values to construct affine certificates.
        cache = BoundCache({('upper', '0'): torch.full((2, 1), 0.25, device=self.device)})
        constraint = Constraint('diagonal', {'input': torch.ones(2, 1, 2, device=self.device)},
                                torch.ones(2, 1, device=self.device))
        prepare(self.graph, self.inputs, cache, self.settings, (constraint,))
        torch.testing.assert_close(cache.tensors['upper', '0'], torch.full((2, 1), 0.25, device=self.device))

    def test_constant_contradiction(self):
        # Detect infeasible constant inequalities even without any graph objective coefficients.
        constraint = Constraint('constant', {}, -torch.ones(2, 1, device=self.device))
        cache = BoundCache()
        prepare(self.graph, self.inputs, cache, self.settings, (constraint,))
        self.assertTrue(bool(cache.tensors['infeasible',].all()))

    def test_scalar_node_constraint(self):
        # Clip batched scalar roots without introducing an artificial feature dimension.
        from neuralsat.abstraction.representation.graph.structure import Graph
        lower = torch.full((2,), -1., device=self.device)
        inputs = {'scalar': Bounds(lower, -lower)}
        constraint = NodeConstraint('scalar_limit', 'scalar', lower, sign=1)
        clipped, _ = prepare(Graph(('scalar',), ()), inputs, BoundCache(), self.settings, (constraint,))
        torch.testing.assert_close(clipped['scalar'].upper, torch.zeros_like(lower))

    def test_clipping_empty_coupled_rows(self):
        # Restore safe arithmetic boxes when clipping destroys the coupled feasible region.
        from neuralsat.abstraction.representation.graph.structure import Graph
        from neuralsat.abstraction.constraints.domains.coupled import CoupledDomain, Coupling
        lower = torch.full((2, 1), -1., device=self.device)
        inputs = {name: Bounds(lower, -lower) for name in ('x', 'y')}
        domain = CoupledDomain((Coupling('x', 'y', torch.tensor(0., device=self.device)),))
        coefficients = {'x': torch.tensor([[[1.], [0.]], [[1.], [0.]]], device=self.device),
                        'y': torch.tensor([[[0.], [-1.]], [[0.], [-1.]]], device=self.device)}
        constraint = Constraint('separated', coefficients,
                                torch.tensor([[-0.5, -0.5], [0.5, 0.5]], device=self.device))
        cache = BoundCache()
        cache.retain_intervals(inputs)
        clipped, support = prepare(Graph(('x', 'y'), ()), inputs, cache, self.settings, (constraint,), domain)
        self.assertEqual(cache.tensors['infeasible',].tolist(), [True, False])
        self.assertTrue(bool(domain.feasible(clipped).all()))
        for name in inputs:
            torch.testing.assert_close(clipped[name].lower[0], inputs[name].lower[0])
            torch.testing.assert_close(clipped[name].upper[0], inputs[name].upper[0])
            torch.testing.assert_close(cache.tensors['lower', name], clipped[name].lower)
        objective = {'x': torch.ones(2, 1, 1, device=self.device)}
        self.assertTrue(bool(torch.isfinite(support.minimum(objective, clipped)).all()))
