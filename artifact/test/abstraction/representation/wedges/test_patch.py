from dataclasses import replace
import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.operators import Conv2d, ReLU, Scale
from neuralsat.abstraction.operators.batch import BatchLift
from neuralsat.abstraction.bounding.optimization.policy import scope
from neuralsat.abstraction.representation.wedges.patch import PatchWedge, coordinates
from neuralsat.abstraction.representation.wedges.dispatch import propagate, concretize
from neuralsat.abstraction.representation.wedges.identity import dense_coordinates, coordinate_objective
from neuralsat.abstraction.representation.wedges.sparse import SparseWedge
from neuralsat.abstraction.representation.wedges.state import dense, retain, detach


class PatchTests(unittest.TestCase):
    # Check local receptive fields against established dense CUDA rules and derivatives.
    def setUp(self):
        # Require the assigned CUDA device and deterministic test initialization.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; CPU fallback prohibited.')
        torch.manual_seed(DEFAULTS.test_seed)
        lower = torch.randn(2, 4, 16, 16, device='cuda', dtype=torch.float64)-1
        self.bounds = Bounds(lower, lower+2)

    def test_grouped_convolution_and_gradients(self):
        # Match grouped strided dilated convolution including clipped origins, bias and value gradients.
        operator = Conv2d(torch.nn.Conv2d(4, 4, 3, stride=2, padding=2, dilation=2, groups=2).cuda().double())
        output = operator.interval(self.bounds)
        positions = torch.tensor([0, 5, 63, 200], device='cuda')
        source = coordinates(output, positions)
        values = source.coefficients.clone().requires_grad_()
        source = PatchWedge(values, source.origins, source.feature_shape)
        (actual,), bias = propagate(source, operator, (self.bounds,), None)
        (expected,), reference_bias = operator.backward(source.dense(), (self.bounds,), None)
        self.assertIsInstance(actual, PatchWedge)
        torch.testing.assert_close(dense(actual), expected)
        torch.testing.assert_close(bias, reference_bias)
        gradient, = torch.autograd.grad(dense(actual).square().sum()+bias.square().sum(), values, retain_graph=True)
        reference, = torch.autograd.grad(expected.square().sum()+reference_bias.square().sum(), values)
        torch.testing.assert_close(gradient, reference)
        torch.testing.assert_close(concretize(actual, self.bounds), self.bounds.minimum(expected))
        with scope(replace(DEFAULTS, patch_max_bytes=1)):
            (fallback,), _ = propagate(source, operator, (self.bounds,), None)
        self.assertIsInstance(fallback, torch.Tensor)
        torch.testing.assert_close(fallback, expected)

    def test_rectifier_padding_and_slope_gradients(self):
        # Ignore off-image coefficients before relaxing ReLU and preserve slope gradients.
        coefficients = torch.randn(2, 3, 4, 3, 3, device='cuda', dtype=torch.float64, requires_grad=True)
        origins = torch.tensor([[[-1, -1], [14, 14], [3, 5]]], device='cuda').expand(2, -1, -1)
        source = PatchWedge(coefficients, origins, (4, 16, 16))
        slope = torch.rand(*source.shape, device='cuda', dtype=torch.float64, requires_grad=True)
        operator = ReLU()
        (actual,), bias = propagate(source, operator, (self.bounds,), slope)
        (expected,), reference_bias = operator.backward(source.dense(), (self.bounds,), slope)
        torch.testing.assert_close(dense(actual), expected)
        torch.testing.assert_close(bias, reference_bias)
        gradients = torch.autograd.grad(dense(actual).square().sum()+bias.sum(), (coefficients, slope), retain_graph=True)
        references = torch.autograd.grad(expected.square().sum()+reference_bias.sum(), (coefficients, slope))
        for actual_gradient, expected_gradient in zip(gradients, references):
            torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_model_batch_and_signed_coordinates(self):
        # Preserve independent model samples through lifted convolution without mixing their objectives.
        lower = self.bounds.lower[:, None].expand(-1, 3, -1, -1, -1).clone()
        inputs = Bounds(lower, lower+2)
        operator = BatchLift(Conv2d(torch.nn.Conv2d(4, 4, 3, padding=1, groups=2).cuda().double()))
        output = operator.interval(inputs)
        positions = torch.tensor([0, 1025, 2049], device='cuda')
        source = coordinates(output, positions)
        torch.testing.assert_close(source.dense(), dense_coordinates(output, positions))
        values = source.coefficients.clone().requires_grad_()
        source = PatchWedge(values, source.origins, source.feature_shape)
        (actual,), bias = propagate(source, operator, (inputs,), None)
        (expected,), reference_bias = operator.backward(source.dense(), (inputs,), None)
        torch.testing.assert_close(dense(actual), expected)
        torch.testing.assert_close(bias, reference_bias)
        gradients = torch.autograd.grad(dense(actual).square().sum()+bias.square().sum(), values, retain_graph=True)
        references = torch.autograd.grad(expected.square().sum()+reference_bias.square().sum(), values)
        torch.testing.assert_close(gradients[0], references[0])
        self.assertIsInstance(coordinate_objective(output, positions, DEFAULTS), PatchWedge)

    def test_mixed_addition_and_retention(self):
        # Sum different origins exactly and retain certificate rows across representation changes.
        positions = torch.tensor([0, 15, 255], device='cuda')
        first = coordinates(self.bounds, positions)
        second = coordinates(self.bounds, positions+256)
        shifted = PatchWedge(first.coefficients, first.origins+1, first.feature_shape)
        sparse = SparseWedge.from_dense(second.dense())
        for left, right in ((first, shifted), (first, sparse), (sparse, first), (first, second.dense()), (second.dense(), first)):
            torch.testing.assert_close(dense(left+right), dense(left)+dense(right))
        mask = torch.tensor([True, False], device='cuda')
        for current, best in ((first, shifted), (first, sparse), (sparse, first), (first.dense(), shifted)):
            actual = retain(current, best, mask)
            expected = torch.where(mask[:, None, None, None, None], dense(current), dense(best))
            torch.testing.assert_close(dense(actual), expected)
        self.assertFalse(detach(first).coefficients.requires_grad)

    def test_generic_crown_and_cache(self):
        # Run the shared optimizer and cache on spatial objectives without representation-specific traversal.
        from neuralsat.abstraction import from_sequential, optimize, propagate as intervals
        from neuralsat.abstraction.representation.state.cache import BoundCache
        from neuralsat.abstraction.operators import Pow2
        model = torch.nn.Sequential(torch.nn.Conv2d(4, 4, 3, padding=1), torch.nn.ReLU(),
                                    torch.nn.Conv2d(4, 2, 3, padding=1)).cuda().double()
        graph = from_sequential(model)
        bounds = intervals(graph, {'input': self.bounds})
        positions = torch.tensor([0, 18, 255], device='cuda')
        source = coordinates(bounds['2'], positions)
        settings = replace(DEFAULTS, slope_iterations=3, optimize_intermediate=False)
        actual = optimize(graph, bounds, {'2': source}, settings=settings)
        expected = optimize(graph, bounds, {'2': source.dense()}, settings=settings)
        torch.testing.assert_close(actual.result.lower, expected.result.lower)
        cache = BoundCache()
        cache.retain(('patch',), actual, wedges=True, scale=torch.ones_like(actual.result.lower))
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in cache.tensors.values()))
        operator = Pow2()
        (fallback,), bias = propagate(coordinates(self.bounds, positions), operator, (self.bounds,), None)
        (reference,), reference_bias = operator.backward(dense_coordinates(self.bounds, positions), (self.bounds,), None)
        self.assertIsInstance(fallback, torch.Tensor)
        torch.testing.assert_close(fallback, reference)
        torch.testing.assert_close(bias, reference_bias)

    def test_restore_distinct_sample_origins(self):
        # Materialize model samples with distinct receptive-field origins instead of discarding their geometry.
        from neuralsat.abstraction.representation.wedges.batch import restore
        values = torch.randn(6, 2, 4, 2, 2, device='cuda', dtype=torch.float64, requires_grad=True)
        origins = torch.zeros(6, 2, 2, device='cuda', dtype=torch.long)
        origins[1, :, 0] = 3
        source = PatchWedge(values, origins, (4, 16, 16))
        actual = restore(source, 2, 3)
        expected = restore(source.dense(), 2, 3)
        self.assertIsInstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected)
        gradient, = torch.autograd.grad(actual.square().sum(), values, retain_graph=True)
        reference, = torch.autograd.grad(expected.square().sum(), values)
        torch.testing.assert_close(gradient, reference)

    def test_coordinate_allocation_guard(self):
        # Reject oversized channel identities before allocating local coefficients.
        positions = torch.tensor([0, 15], device='cuda')
        settings = replace(DEFAULTS, patch_max_bytes=1)
        source = coordinate_objective(self.bounds, positions, settings)
        self.assertIsInstance(source, SparseWedge)
        torch.testing.assert_close(source.dense(), dense_coordinates(self.bounds, positions))
        with scope(settings):
            direct = coordinates(self.bounds, positions)
        self.assertIsInstance(direct, SparseWedge)

    def test_lifted_matrix_shape_fallback(self):
        # Preserve lifted sequence or matrix features that cannot retain channel-spatial patch axes.
        lower = torch.randn(2, 3, 5, 7, device='cuda', dtype=torch.float64)-1
        inputs = Bounds(lower, lower+2)
        source = coordinates(inputs, torch.tensor([0, 50], device='cuda'))
        operator = BatchLift(ReLU())
        slope = operator.initialize_slope((inputs,), source.shape[1]).requires_grad_()
        (actual,), bias = propagate(source, operator, (inputs,), slope)
        (expected,), reference_bias = operator.backward(source.dense(), (inputs,), slope)
        torch.testing.assert_close(dense(actual), expected)
        torch.testing.assert_close(bias, reference_bias)
        gradient, = torch.autograd.grad(dense(actual).square().sum(), slope, retain_graph=True)
        reference, = torch.autograd.grad(expected.square().sum(), slope)
        torch.testing.assert_close(gradient, reference)

    def test_registered_coordinate_factory(self):
        # Admit a new coordinate backend without changing the shared dispatcher or settings schema.
        from neuralsat.abstraction.representation.wedges.identity import coordinate_factories
        coordinate_factories.register('test_dense_coordinates')(coordinate_factories.resolve('dense'))
        positions = torch.tensor([0, 17], device='cuda')
        settings = replace(DEFAULTS, spatial_intermediate_representation='test_dense_coordinates')
        actual = coordinate_objective(self.bounds, positions, settings)
        torch.testing.assert_close(actual, dense_coordinates(self.bounds, positions))
