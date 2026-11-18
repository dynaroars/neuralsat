import unittest
import torch
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.operators.reduction import Minimum
from neuralsat.settings import DEFAULTS


class MinimumTests(unittest.TestCase):
    # Group regression checks for minimum behavior.
    def test_simplex_planes_are_batched_and_differentiable(self):
        # Check simplex planes are batched and differentiable.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; no CPU fallback.')
        torch.manual_seed(DEFAULTS.test_seed)
        options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        lower = torch.randn(2, 3, 4, **options)
        bounds = Bounds(lower, lower + torch.rand_like(lower))
        operator = Minimum()
        weights = torch.randn(2, 5, 3, 4, **options)
        operator.project_slope(weights)
        torch.testing.assert_close(weights.sum(-1), torch.ones(2, 5, 3, **options))
        self.assertTrue((weights >= 0).all())
        weights.requires_grad_()
        wedge = torch.randn(2, 5, 3, **options)
        parents, intercept = operator.backward(wedge, (bounds,), weights)
        samples = lower[None] + torch.rand(20, *lower.shape, **options) * (bounds.upper - bounds.lower)[None]
        plane = (parents[0][None] * samples[:, :, None]).sum((-1, -2)) + intercept[None]
        actual = (wedge[None] * samples.amin(-1)[:, :, None]).sum(-1)
        self.assertTrue((plane <= actual + DEFAULTS.test_tolerance).all())
        (bounds.minimum(parents[0]) + intercept).sum().backward()
        self.assertTrue(torch.isfinite(weights.grad).all())
