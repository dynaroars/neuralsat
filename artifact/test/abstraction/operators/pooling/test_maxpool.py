import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.operators.pooling.maxpool import MaxPool


class MaxPoolTests(unittest.TestCase):
    # Group regression checks for max pool behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}

    def test_maxpool_ceil_and_padding(self):
        # Check maxpool ceil and padding.
        module = torch.nn.MaxPool2d(3, stride=2, padding=1, ceil_mode=True)
        operator = MaxPool(module)
        lower = torch.randn(2, 2, 6, 7, **self.options)
        bounds = Bounds(lower, lower+1)
        shape = module(lower).shape
        wedge = torch.randn(shape[0], 3, *shape[1:], **self.options)
        parents, bias = operator.backward(wedge, (bounds,), None)
        result = bounds.minimum(parents[0])+bias
        points = lower+torch.rand(100, *lower.shape, **self.options)
        outputs = module(points.flatten(0, 1)).reshape(100, *shape)
        actual = (outputs[:, :, None]*wedge[None]).flatten(3).sum(-1)
        self.assertTrue((actual >= result[None]-DEFAULTS.test_tolerance).all())
