import unittest
import torch
import torch.nn.functional as functional
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.operators.convolution.conv import Conv2d


class ConvolutionIntervalTests(unittest.TestCase):
    # Compare midpoint-radius convolution intervals and derivatives against signed endpoint propagation.
    def setUp(self):
        # Require CUDA and fix the seed for grouped, dilated and asymmetric convolution fixtures.
        if not torch.cuda.is_available():
            raise RuntimeError('Convolution interval tests require CUDA.')
        torch.manual_seed(DEFAULTS.test_seed)

    def test_endpoints_and_gradients(self):
        # Preserve both interval endpoints and input gradients for bias, groups, dilation and uneven stride.
        for bias in (False, True):
            layer = torch.nn.Conv2d(4, 6, (2, 3), stride=(2, 1), padding=(1, 2),
                                    dilation=(2, 1), groups=2, bias=bias).cuda().double()
            operator = Conv2d(layer)
            lower = torch.randn(2, 4, 5, 7, device='cuda', dtype=torch.float64, requires_grad=True)
            upper = (lower.detach()+torch.rand_like(lower)).requires_grad_(True)
            result = operator.interval(Bounds(lower, upper))
            weight = operator.weight
            positive, negative = weight.clamp(min=0), weight.clamp(max=0)
            options = dict(stride=layer.stride, padding=layer.padding, dilation=layer.dilation, groups=layer.groups)
            expected_lower = functional.conv2d(lower, positive, operator.bias, **options)+functional.conv2d(upper, negative, **options)
            expected_upper = functional.conv2d(upper, positive, operator.bias, **options)+functional.conv2d(lower, negative, **options)
            torch.testing.assert_close(result.lower, expected_lower)
            torch.testing.assert_close(result.upper, expected_upper)
            coefficients = torch.randn_like(result.lower)
            gradients = torch.autograd.grad(((result.lower+2*result.upper)*coefficients).sum(), (lower, upper))
            expected = torch.autograd.grad(((expected_lower+2*expected_upper)*coefficients).sum(), (lower, upper))
            for actual, reference in zip(gradients, expected, strict=True):
                torch.testing.assert_close(actual, reference)

    def test_singleton(self):
        # Recover the original convolution exactly on a singleton input interval.
        layer = torch.nn.Conv2d(2, 3, 3, padding=1).cuda()
        point = torch.randn(2, 2, 4, 5, device='cuda')
        result = Conv2d(layer).interval(Bounds(point, point))
        expected = layer(point)
        torch.testing.assert_close(result.lower, expected, rtol=0, atol=0)
        torch.testing.assert_close(result.upper, expected, rtol=0, atol=0)
