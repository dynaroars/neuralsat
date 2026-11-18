from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.representation.slopes.features import FeatureSlopeView, FeatureMap
from neuralsat.abstraction.representation.slopes.view import materialize, gather
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.operators import Conv2d, ReLU, PReLU
from neuralsat.abstraction.operators.batch import BatchLift
from neuralsat.abstraction.bounding.providers.slopes.spatial import Spatial
from neuralsat.abstraction.bounding.providers.slopes.features import Unstable
from neuralsat.abstraction.bounding.providers.objective import IntermediateObjective


class SlopeFeatureTests(unittest.TestCase):
    # Compare compressed source parameters against dense relaxations across model batches and coefficient paths.
    def setUp(self):
        # Require CUDA and make source-feature compression and target sharing explicit in every fixture.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; CPU fallback prohibited.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.settings = replace(DEFAULTS, slope_dtype='float64', intermediate_slope_policy='spatial',
                                spatial_slope_threshold=1, intermediate_slope_feature_policy='unstable',
                                joint_checkpoint=False)

    def graph(self, samples=None):
        # Create stable, unstable, and zero-width source intervals with different sample-specific unstable counts.
        shape = (2, 2, 4, 4) if samples is None else (2, samples, 2, 4, 4)
        lower = torch.ones(shape, device='cuda', dtype=torch.float64)
        upper = lower+1
        groups = ((0, 17), (2, 17)) if samples is None else ((0, 17, 35), (2, 17, 39))
        for batch, indices in enumerate(groups):
            lower[batch].flatten()[list(indices)] = -1
        lower.flatten(1)[:, 5], upper.flatten(1)[:, 5] = -2, -1
        lower.flatten(1)[:, 7], upper.flatten(1)[:, 7] = 0, 0
        module = torch.nn.Conv2d(2, 2, 1, bias=False).cuda().double()
        with torch.no_grad():
            module.weight.copy_(torch.tensor([[1., -.5], [-.25, 1.]], device='cuda').reshape(2, 2, 1, 1))
        rectifier, convolution = ReLU(), Conv2d(module)
        if samples is not None:
            rectifier, convolution = BatchLift(rectifier), BatchLift(convolution)
        graph = Graph(('x',), (Node('r', rectifier, ('x',)), Node('y', convolution, ('r',))))
        inputs = {'x': Bounds(lower, upper)}
        return graph, inputs, propagate(graph, inputs)

    def objectives(self, graph, bounds, positions, settings):
        # Construct two chunks sharing the same target parameter and source-feature banks.
        allocation = Spatial(graph, 'y', positions, bounds, settings, None, None)
        chunks = (positions[:positions.numel()//2], positions[positions.numel()//2:])
        objectives = [IntermediateObjective(graph, 'y', chunk, bounds, settings, None, allocation) for chunk in chunks]
        return allocation, objectives

    def values(self, objectives, bounds):
        # Restore the complete positive-then-negative objective ordering across chunked evaluations.
        values = [objective.evaluate(bounds) for objective in objectives]
        return torch.cat([value[:, :objective.positions.numel()] for value, objective in zip(values, objectives)]
                         +[value[:, objective.positions.numel():] for value, objective in zip(values, objectives)], 1)

    def test_compact_bounds_gradients_and_checkpoint(self):
        # Remove exactly zero-gradient stable parameters while preserving shared-row gradients and bound values.
        for samples in (None, 2):
            graph, _, bounds = self.graph(samples)
            selected = [0, 2, 16, 17] if samples is None else [0, 2, 16, 17, 32, 35, 48, 39]
            positions = torch.tensor(selected, device='cuda')
            for checkpoint in (False, True):
                configured = replace(self.settings, joint_checkpoint=checkpoint)
                compact, chunks = self.objectives(graph, bounds, positions, configured)
                ordinary, reference = self.objectives(graph, bounds, positions,
                                                      replace(configured, intermediate_slope_feature_policy='dense'))
                mapping = chunks[0].layout.features['r'].mapping
                small, full = compact.parameters['r'], ordinary.parameters['r']
                with torch.no_grad():
                    full.uniform_(.1, .9)
                    small.copy_(full.flatten(2).index_select(2, mapping.indices))
                small.requires_grad_()
                full.requires_grad_()
                actual, expected = self.values(chunks, bounds), self.values(reference, bounds)
                torch.testing.assert_close(actual, expected)
                weights = torch.arange(1, actual.shape[1]+1, device='cuda', dtype=actual.dtype)
                gradient, = torch.autograd.grad((actual*weights).sum(), small)
                dense_gradient, = torch.autograd.grad((expected*weights).sum(), full)
                torch.testing.assert_close(gradient, dense_gradient.flatten(2).index_select(2, mapping.indices))
                absent = torch.ones(mapping.lookup.numel(), device='cuda', dtype=torch.bool)
                absent[mapping.indices] = False
                self.assertEqual(int(torch.count_nonzero(dense_gradient.flatten(2)[..., absent])), 0)
                self.assertLess(small.numel(), full.numel())
                self.assertIs(chunks[0].layout.features['r'].mapping, chunks[1].layout.features['r'].mapping)
                with torch.no_grad():
                    small.mul_(4).sub_(1)
                    chunks[0].project()
                self.assertTrue(torch.all((small >= 0) & (small <= 1)))

    def test_sentinel_and_empty_bank_gradients(self):
        # Make absent stable coordinates contribute zero rather than alias the final or first compact feature.
        indices = torch.tensor([1, 3], device='cuda')
        mapping = FeatureMap(indices, (5,), 2)
        bank = torch.randn(2, 2, 2, device='cuda', dtype=torch.float64, requires_grad=True)
        view = FeatureSlopeView(bank, torch.tensor([1, 0, 1], device='cuda'), mapping)
        locations = torch.tensor([0, 2, 4], device='cuda')[None, None].expand(2, 3, -1)
        result = gather(view, locations)
        torch.testing.assert_close(result, torch.zeros_like(result))
        gradient, = torch.autograd.grad(result.sum(), bank)
        torch.testing.assert_close(gradient, torch.zeros_like(gradient))
        empty = bank.new_empty(2, 2, 0, requires_grad=True)
        empty_map = FeatureMap(indices[:0], (5,), 2)
        dense = materialize(FeatureSlopeView(empty, view.rows, empty_map))
        torch.testing.assert_close(dense, torch.zeros_like(dense))
        self.assertEqual(torch.autograd.grad(dense.sum(), empty)[0].numel(), 0)

    def test_dense_expansion_folded_batches_and_gradients(self):
        # Scatter compact features across repeated logical batches without leaking parameters between model samples.
        mapping = FeatureMap(torch.tensor([0, 3, 5, 7], device='cuda'), (2, 4), 2)
        bank = torch.randn(2, 3, 4, device='cuda', dtype=torch.float64, requires_grad=True)
        rows = torch.tensor([2, 0, 2], device='cuda')
        view = FeatureSlopeView(bank, rows, mapping).merge()
        view = view.index_select(0, torch.tensor([3, 0, 3, 2], device='cuda'))
        actual = materialize(view)
        coordinates = torch.arange(4, device='cuda')[None, None].expand(4, 3, -1)
        expected = gather(view, coordinates)
        torch.testing.assert_close(actual, expected)
        weights = torch.randn_like(actual)
        actual_gradient, = torch.autograd.grad((actual*weights).sum(), bank, retain_graph=True)
        expected_gradient, = torch.autograd.grad((expected*weights).sum(), bank)
        torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_fixed_map_threshold_and_stable_sources(self):
        # Keep source maps fixed after tightening and use dense storage above the selected sparsity threshold.
        graph, _, bounds = self.graph()
        node = graph.nodes[0]
        allocator = Unstable(self.settings)
        first, layout = allocator.initialize(node, bounds, 4)
        tightened = dict(bounds)
        tightened['x'] = Bounds(torch.where(bounds['x'].upper > 0, bounds['x'].lower.clamp(min=0), bounds['x'].lower), bounds['x'].upper)
        second, updated = allocator.initialize(node, tightened, 4)
        self.assertIs(layout.mapping, updated.mapping)
        torch.testing.assert_close(first, second)
        all_unstable = dict(bounds)
        all_unstable['x'] = Bounds(-torch.ones_like(bounds['x'].lower), torch.ones_like(bounds['x'].upper))
        full, full_layout = Unstable(self.settings).initialize(node, all_unstable, 4)
        self.assertIsNone(full_layout)
        self.assertEqual(full.shape, (2, 4, 2, 4, 4))
        stable = dict(bounds)
        stable['x'] = Bounds(torch.zeros_like(bounds['x'].lower), torch.zeros_like(bounds['x'].upper))
        self.assertEqual(Unstable(self.settings).initialize(node, stable, 4), (None, None))

    def test_scalar_relu_and_prelu(self):
        # Preserve scalar feature layouts and complete scalar PReLU bounds without introducing a batch axis.
        cases = ((ReLU(), torch.nn.ReLU(), [0., 0., 0.], [2., 0., 0.]),
                 (PReLU(-.5), torch.nn.PReLU(1, -.5).cuda().double(), [0., .5, 0.], [2., 1., 0.]))
        for operator, concrete, expected_lower, expected_upper in cases:
            graph = Graph(('x',), (Node('r', operator, ('x',)),))
            lower = torch.tensor([-1., -2., 0.], device='cuda', dtype=torch.float64)
            upper = torch.tensor([2., -1., 0.], device='cuda', dtype=torch.float64)
            bounds = propagate(graph, {'x': Bounds(lower, upper)})
            allocator = Unstable(replace(self.settings, intermediate_slope_feature_sparsity=1.))
            bank, layout = allocator.initialize(graph.nodes[0], bounds, 2)
            self.assertEqual(layout.mapping.shape, ())
            bank.requires_grad_()
            view = layout.view(bank)
            self.assertEqual(materialize(view).shape, (3, 2))
            wedge = torch.tensor([[1., -1.]], device='cuda', dtype=torch.float64).expand(3, -1)
            from neuralsat.abstraction.representation.wedges.dispatch import propagate as backward
            (actual,), bias = backward(wedge, operator, (bounds['x'],), view)
            (expected,), reference_bias = operator.backward(wedge, (bounds['x'],), materialize(view))
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(bias, reference_bias)
            self.assertEqual(bounds['r'].lower.shape, (3,))
            torch.testing.assert_close(bounds['r'].lower, lower.new_tensor(expected_lower))
            torch.testing.assert_close(bounds['r'].upper, lower.new_tensor(expected_upper))
            samples = torch.stack((lower, (lower+upper)/2, upper))
            outputs = concrete(samples)
            certificate = bounds['x'].minimum(actual)+bias
            self.assertTrue(torch.all(certificate[None] <= outputs[:, :, None]*wedge[None]+DEFAULTS.test_tolerance))
            stable = dict(bounds, x=Bounds(torch.ones_like(lower), torch.ones_like(upper)*2))
            self.assertEqual(Unstable(self.settings).initialize(graph.nodes[0], stable, 2), (None, None))
            torch.testing.assert_close(torch.autograd.grad(actual.sum(), bank, retain_graph=True)[0],
                                       torch.autograd.grad(expected.sum(), bank)[0])
        with self.assertRaises(ValueError):
            PReLU(torch.tensor([.1, .2], device='cuda')).interval(Bounds(lower, upper))

    def test_public_optimized_bounds_preserve_dense_result(self):
        # Run shared CROWN optimization with compact intermediates and compare its retained certificate to dense parameters.
        from neuralsat.abstraction.bounding.optimization.optimizer import optimize
        graph, inputs, _ = self.graph()
        graph = Graph(graph.inputs, (*graph.nodes, Node('z', ReLU(), ('y',))))
        bounds = propagate(graph, inputs)
        objective = torch.randn(2, 1, 2, 4, 4, device='cuda', dtype=torch.float64)
        settings = replace(self.settings, slope_iterations=3, intermediate_chunk_size=2)
        actual = optimize(graph, dict(bounds), {'z': objective}, settings=settings, joint_inputs=inputs)
        expected = optimize(graph, dict(bounds), {'z': objective},
                            settings=replace(settings, intermediate_slope_feature_policy='dense'), joint_inputs=inputs)
        torch.testing.assert_close(actual.result.lower, expected.result.lower)
        self.assertEqual(len(actual.history), len(expected.history))
        for value, reference in zip(actual.history, expected.history, strict=True):
            torch.testing.assert_close(value, reference)
