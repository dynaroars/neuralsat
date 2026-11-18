import unittest
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.operators.conversion import from_module


class ConvTransposeTests(unittest.TestCase):
    # Group regression checks for conv transpose behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}

    def test_transpose_convolution_exact_point(self):
        # Check transpose convolution exact point.
        module = torch.nn.ConvTranspose2d(2, 3, 3, stride=2, padding=1, output_padding=1).to(**self.options)
        operator = from_module(module)
        point = torch.randn(2, 2, 4, 4, **self.options)
        shape = module(point).shape
        wedge = torch.randn(shape[0], 3, *shape[1:], **self.options)
        parents, bias = operator.backward(wedge, (Bounds(point, point),), None)
        actual = (module(point)[:, None]*wedge).flatten(2).sum(-1)
        torch.testing.assert_close(Bounds(point, point).minimum(parents[0])+bias, actual)
