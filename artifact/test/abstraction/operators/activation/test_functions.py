import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.operators.activation import Sigmoid, Tanh, Erf, Sqrt


class ActivationTests(unittest.TestCase):
    # Group regression checks for activation behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}

    def test_scurve_and_sqrt_planes(self):
        # Check scurve and sqrt planes.
        lower = torch.tensor([[-10., -1., -0.1, 0., 1., -2.]], **self.options)
        upper = torch.tensor([[0.1, 1., 10., 0., 2., -1.]], **self.options)
        points = lower+torch.rand(100, *lower.shape, **self.options)*(upper-lower)
        for operator, function in ((Sigmoid(), torch.sigmoid), (Tanh(), torch.tanh), (Erf(), torch.erf)):
            for location in (0., 0.5, 1.):
                lk, lb, uk, ub = operator.curve.planes(lower, upper, location)
                outputs = function(points)
                self.assertTrue((lk*points+lb <= outputs+DEFAULTS.test_tolerance).all())
                self.assertTrue((uk*points+ub >= outputs-DEFAULTS.test_tolerance).all())
        operator = Sqrt()
        lk, lb, uk, ub = operator.curve.planes(torch.zeros_like(lower), torch.ones_like(upper), 0.)
        self.assertTrue(torch.isfinite(uk).all())
        x = torch.rand_like(points)
        self.assertTrue((lk*x+lb <= x.sqrt()+DEFAULTS.test_tolerance).all())
        self.assertTrue((uk*x+ub >= x.sqrt()-DEFAULTS.test_tolerance).all())
