import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.operators.linear.matmul import MatMul


class MatMulTests(unittest.TestCase):
    # Group regression checks for mat mul behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}

    def test_dynamic_matmul(self):
        # Check dynamic matmul.
        left = torch.randn(2, 3, 4, **self.options)
        right = torch.randn(2, 4, 5, **self.options)
        bounds = (Bounds(left, left+1), Bounds(right, right+1))
        wedge = torch.randn(2, 7, 3, 5, **self.options)
        parents, bias = MatMul().backward(wedge, bounds, None)
        lower = bias+sum(value.minimum(weight) for value, weight in zip(bounds, parents))
        x = left+torch.rand(100, *left.shape, **self.options)
        y = right+torch.rand(100, *right.shape, **self.options)
        actual = ((x@y)[:, :, None]*wedge[None]).flatten(3).sum(-1)
        self.assertTrue((actual >= lower[None]-DEFAULTS.test_tolerance).all())
