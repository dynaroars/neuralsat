import unittest
import torch
from neuralsat.abstraction.constraints.hidden.hull import plane
from neuralsat.abstraction.constraints.hidden.indicator import propagate
from neuralsat.abstraction.operators.activation.relu import ReLU
from neuralsat.abstraction.bounding.intervals.bounds import Bounds


class IndicatorHullTests(unittest.TestCase):
    # Validate the joint relaxation against every vertex of the weighted ReLU-phase graph.
    def setUp(self):
        # Exercise the same CUDA arithmetic used by batched CROWN propagation.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.device = 'cuda'

    def test_every_plane_is_below_all_four_vertices(self):
        # Cover both coefficient signs, all hull regimes, asymmetric intervals, and slope endpoints.
        weights = torch.tensor([-3., -1., 0., 1., 3.], device=self.device, dtype=torch.float64)
        coefficients = torch.tensor([-8., -2., 0., 2., 8.], device=self.device, dtype=torch.float64)
        alphas = torch.tensor([0., .2, .5, .8, 1.], device=self.device, dtype=torch.float64)
        wedge, coefficient, alpha = torch.cartesian_prod(weights, coefficients, alphas).T
        lower, upper = torch.full_like(wedge, -2.), torch.full_like(wedge, 3.)
        gradient, bias = plane(wedge, coefficient, lower, upper, alpha)
        actual = torch.stack((torch.zeros_like(wedge), torch.zeros_like(wedge), coefficient, wedge*upper+coefficient))
        bound = torch.stack((gradient*lower+bias, bias, bias, gradient*upper+bias))
        self.assertTrue(bool((bound <= actual+1e-12).all()))

    def test_convex_regimes_expose_both_exact_facets(self):
        # Retain useful outer slopes even when the ordinary output wedge is zero or negative.
        wedge = torch.tensor([0., 0., -1., -1.], device=self.device, dtype=torch.float64)
        coefficient = torch.tensor([1., -1., 3., -3.], device=self.device, dtype=torch.float64)
        lower, upper = torch.full_like(wedge, -1.), torch.full_like(wedge, 1.)
        left, bias = plane(wedge, coefficient, lower, upper, torch.zeros_like(wedge))
        right, other = plane(wedge, coefficient, lower, upper, torch.ones_like(wedge))
        torch.testing.assert_close(left, torch.tensor([0., -1., 0., -3.], device=self.device, dtype=torch.float64))
        torch.testing.assert_close(right, torch.tensor([1., 0., 2., -1.], device=self.device, dtype=torch.float64))
        torch.testing.assert_close(bias, coefficient.clamp(max=0))
        torch.testing.assert_close(other, bias)

    def test_indicator_plane_cancels_upstream_input_term(self):
        # Improve the exact bound of z minus half x from minus one-half to zero.
        value = torch.tensor([[-1.]], device=self.device, dtype=torch.float64)
        wedge = torch.zeros((1, 1, 1), device=self.device, dtype=torch.float64)
        coefficient = torch.ones_like(wedge, requires_grad=True)
        parents, bias = propagate(ReLU(), wedge, (Bounds(value, -value),), torch.full_like(wedge, .5), coefficient)
        final = bias+(parents[0]-.5).abs().flatten(2).sum(-1)*value
        torch.testing.assert_close(final, torch.zeros_like(final))
        final.sum().backward()
        self.assertTrue(bool(torch.isfinite(coefficient.grad).all()))

    def test_zero_cut_preserves_ordinary_relu_exactly(self):
        # Retain the original CROWN plane bit-for-bit when no phase multiplier contributes.
        lower = torch.tensor([[-2., -1., 0., 1.]], device=self.device, dtype=torch.float64)
        upper = torch.tensor([[3., 2., 0., 2.]], device=self.device, dtype=torch.float64)
        wedge = torch.tensor([[[-3., 2., -1., 4.]]], device=self.device, dtype=torch.float64)
        slope = torch.full_like(wedge, .37)
        expected, expected_bias = ReLU().backward(wedge, (Bounds(lower, upper),), slope)
        parents, bias = propagate(ReLU(), wedge, (Bounds(lower, upper),), slope, torch.zeros_like(wedge))
        self.assertTrue(torch.equal(parents[0], expected[0]))
        self.assertTrue(torch.equal(bias, expected_bias))
