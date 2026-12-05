import unittest
import torch
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.intervals.support import center_radius, terms
from neuralsat.abstraction.representation.wedges.sparse import SparseWedge
from neuralsat.abstraction.representation.wedges.patch import PatchWedge
from neuralsat.abstraction.representation.wedges.patch.geometry import gather, positions


class SupportTests(unittest.TestCase):
    # Match box-support values and midpoint subgradients across dense, sparse, and patch coefficients.
    def setUp(self):
        # Require CUDA and use non-centered intervals that expose doubled zero-coefficient derivatives.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; CPU fallback prohibited.')
        self.lower = torch.tensor([[2., -7., -1., 5.]], device='cuda', dtype=torch.float64)
        self.upper = torch.tensor([[4., -3., 2., 8.]], device='cuda', dtype=torch.float64)
        self.coefficients = torch.tensor([[[0., 0., 1., -2.], [1., -1., 0., 0.]]], device='cuda', dtype=torch.float64)

    def __gradient(self, coefficients, lower, upper):
        # Use interval endpoints off zero and the reference midpoint subgradient at zero.
        return torch.where(coefficients > 0, lower, torch.where(coefficients < 0, upper, (lower+upper)*.5))

    def test_dense_and_pointwise_support(self):
        # Preserve endpoint-minimum values while selecting a valid midpoint derivative for zero coefficients.
        coefficients = self.coefficients.clone().requires_grad_()
        bounds = Bounds(self.lower, self.upper)
        actual = bounds.minimum(coefficients)
        expected = (coefficients.clamp(min=0)*self.lower[:, None]+coefficients.clamp(max=0)*self.upper[:, None]).sum(-1)
        torch.testing.assert_close(actual, expected)
        gradient, = torch.autograd.grad(actual.sum(), coefficients)
        torch.testing.assert_close(gradient, self.__gradient(coefficients, self.lower[:, None], self.upper[:, None]))
        pointwise = terms(coefficients, self.lower[:, None], self.upper[:, None])
        torch.testing.assert_close(pointwise.sum(-1), expected)
        torch.testing.assert_close(torch.autograd.grad(pointwise.sum(), coefficients)[0], gradient)

    def test_sparse_explicit_zero_entries(self):
        # Preserve zero-entry coefficient gradients even when sparse storage contains explicit zeros.
        values = self.coefficients.flatten().clone().requires_grad_()
        rows = torch.arange(2, device='cuda').repeat_interleave(4)
        features = torch.arange(4, device='cuda').repeat(2)
        indices = torch.stack((torch.zeros_like(rows), rows, features))
        wedge = SparseWedge(torch.sparse_coo_tensor(indices, values, (1, 2, 4)), (4,))
        actual = wedge.minimum(Bounds(self.lower, self.upper))
        expected = Bounds(self.lower, self.upper).minimum(self.coefficients)
        torch.testing.assert_close(actual, expected)
        gradient, = torch.autograd.grad(actual.sum(), values)
        torch.testing.assert_close(gradient.reshape_as(self.coefficients),
                                   self.__gradient(self.coefficients, self.lower[:, None], self.upper[:, None]))

    def test_patch_padding_and_zero_entries(self):
        # Keep padding coefficients inactive while using midpoint derivatives for real zero-valued patch entries.
        coefficients = self.coefficients.reshape(1, 2, 1, 2, 2).clone().requires_grad_()
        origins = torch.tensor([[[0, 0], [-1, 0]]], device='cuda')
        wedge = PatchWedge(coefficients, origins, (1, 2, 2))
        bounds = Bounds(self.lower.reshape(1, 1, 2, 2), self.upper.reshape(1, 1, 2, 2))
        actual = wedge.minimum(bounds)
        expected = bounds.minimum(wedge.dense())
        torch.testing.assert_close(actual, expected)
        gradient, = torch.autograd.grad(actual.sum(), coefficients)
        _, valid = positions(origins, coefficients.shape, wedge.feature_shape)
        selected = self.__gradient(coefficients, gather(bounds.lower, wedge), gather(bounds.upper, wedge))
        torch.testing.assert_close(gradient, torch.where(valid[:, :, None], selected, 0.))

    def test_scalar_and_mixed_precision(self):
        # Preserve scalar feature shapes and promoted values without losing coefficient-gradient precision.
        coefficients = torch.zeros(1, 2, device='cuda', requires_grad=True)
        bounds = Bounds(self.lower[:, 0], self.upper[:, 0])
        actual = bounds.minimum(coefficients)
        self.assertEqual(actual.dtype, torch.float64)
        self.assertEqual(actual.shape, (1, 2))
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), coefficients)[0], torch.full_like(coefficients, 3.))

    def test_finite_extremes_and_subnormal_constants(self):
        # Avoid overflowing representable centers and preserve exact singleton subnormal intervals.
        maximum = torch.finfo(torch.float64).max
        lower = torch.tensor([maximum/2, -maximum, 0.], device='cuda', dtype=torch.float64)
        upper = torch.tensor([maximum, maximum, 0.], device='cuda', dtype=torch.float64)
        tiny = torch.nextafter(lower[2], lower.new_tensor(1.))
        lower[2], upper[2] = tiny, tiny
        center, radius = center_radius(lower, upper)
        self.assertTrue(torch.isfinite(center).all())
        self.assertTrue(torch.isfinite(radius).all())
        self.assertEqual(center[2], tiny)
        self.assertEqual(radius[2], 0)
        torch.testing.assert_close(terms(torch.tensor([1., 0., -1.], device='cuda'), lower, upper),
                                   torch.stack((lower[0], lower.new_tensor(0.), -tiny)))

    def test_adjacent_endpoints_and_broadcast_gradients(self):
        # Preserve adjacent floating endpoints exactly and reduce all broadcast operand gradients correctly.
        lower = torch.ones(1, 1, device='cuda', requires_grad=True)
        upper = torch.nextafter(lower.detach(), torch.full_like(lower, torch.inf)).requires_grad_()
        coefficients = torch.tensor([[1., -1., 0.], [2., -2., 0.]], device='cuda', requires_grad=True)
        result = terms(coefficients, lower, upper)
        self.assertEqual(result[0, 0], lower[0, 0])
        self.assertEqual(result[0, 1], -upper[0, 0])
        gradients = torch.autograd.grad(result.sum(), (coefficients, lower, upper))
        torch.testing.assert_close(gradients[0], self.__gradient(coefficients, lower, upper), rtol=0, atol=0)
        torch.testing.assert_close(gradients[1], lower.new_tensor([[3.]]))
        torch.testing.assert_close(gradients[2], upper.new_tensor([[-3.]]))

    def test_dense_asymmetric_endpoints(self):
        # Preserve the selected endpoint when the interval midpoint loses the smaller magnitude endpoint.
        lower = self.lower.new_tensor([[-2**54], [-1.]])
        upper = self.upper.new_tensor([[1.], [2**54]])
        coefficients = self.coefficients.new_tensor([[[-1.]], [[1.]]])
        torch.testing.assert_close(Bounds(lower, upper).minimum(coefficients), lower.new_tensor([[-1.], [-1.]]))

    def test_dense_endpoint_and_coefficient_gradients(self):
        # Match all operand derivatives between batched matrix support and the pointwise endpoint formulation.
        lower = self.lower.repeat(2, 1).requires_grad_()
        upper = self.upper.repeat(2, 1).requires_grad_()
        coefficients = self.coefficients.repeat(2, 1, 1).requires_grad_()
        gradient = lower.new_tensor([[1., -2.], [3., .5]])
        actual = Bounds(lower, upper).minimum(coefficients)
        expected = terms(coefficients, lower[:, None], upper[:, None]).sum(-1)
        torch.testing.assert_close(actual, expected)
        inputs = coefficients, lower, upper
        for result, reference in zip(torch.autograd.grad(actual, inputs, gradient),
                                     torch.autograd.grad(expected, inputs, gradient), strict=True):
            torch.testing.assert_close(result, reference)

    def test_dense_overflow_cannot_certify_a_finite_objective(self):
        # Discard a nonfinite signed accumulation instead of turning overflow into an infeasibility certificate.
        maximum = torch.finfo(self.lower.dtype).max
        point = torch.full_like(self.lower[:, :3], maximum)
        coefficients = self.coefficients.new_tensor([[[1., -1., 1.]]], requires_grad=True)
        result = Bounds(point, point).minimum(coefficients)
        self.assertEqual(result.item(), -torch.inf)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), coefficients)[0], torch.zeros_like(coefficients))

    def test_invalid_rows_do_not_contaminate_endpoint_gradients(self):
        # Discard nonfinite coefficient rows while preserving finite rows and their endpoint derivatives.
        lower = self.lower[:, :3].clone().requires_grad_()
        upper = self.upper[:, :3].clone().requires_grad_()
        coefficients = self.coefficients.new_tensor([[[torch.inf, 0., 0.], [1., -1., 0.]]], requires_grad=True)
        result = Bounds(lower, upper).minimum(coefficients)
        self.assertEqual(result[0, 0], -torch.inf)
        self.assertEqual(result[0, 1], 5)
        gradients = torch.autograd.grad(result.sum(), (coefficients, lower, upper))
        torch.testing.assert_close(gradients[0][:, 0], torch.zeros_like(lower))
        torch.testing.assert_close(gradients[1], lower.new_tensor([[1., 0., 0.]]))
        torch.testing.assert_close(gradients[2], upper.new_tensor([[0., -1., 0.]]))
