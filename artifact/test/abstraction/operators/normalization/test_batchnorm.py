import unittest
import torch
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.operators import BatchNorm, from_module
from neuralsat.settings import DEFAULTS


class BatchNormTests(unittest.TestCase):
    # Group regression checks for batch norm behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required.')
        torch.manual_seed(DEFAULTS.test_seed)
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}

    def test_interval_and_backward_match_fixed_statistics(self):
        # Check interval and backward match fixed statistics.
        for factory, shape in ((torch.nn.BatchNorm1d, (2, 3)), (torch.nn.BatchNorm1d, (2, 3, 4)),
                               (torch.nn.BatchNorm2d, (2, 3, 4, 5))):
            for affine in (True, False):
                with self.subTest(shape=shape, affine=affine):
                    module = factory(3, affine=affine).to(**self.options).eval()
                    with torch.no_grad():
                        module.running_mean.copy_(torch.randn(3, **self.options))
                        module.running_var.copy_(1+torch.rand(3, **self.options))
                        if affine:
                            module.weight.copy_(torch.tensor([-2., 0., 3.], **self.options))
                            module.bias.copy_(torch.randn(3, **self.options))
                    operator = from_module(module)
                    self.assertIsInstance(operator, BatchNorm)
                    lower = torch.randn(shape, **self.options)
                    inputs = Bounds(lower, lower+torch.rand_like(lower))
                    outputs = operator.interval(inputs)
                    expected_lower = torch.minimum(module(inputs.lower), module(inputs.upper))
                    expected_upper = torch.maximum(module(inputs.lower), module(inputs.upper))
                    torch.testing.assert_close(outputs.lower, expected_lower)
                    torch.testing.assert_close(outputs.upper, expected_upper)
                    wedge = torch.randn(shape[0], 2, *shape[1:], **self.options)
                    parents, bias = operator.backward(wedge, (inputs,), None)
                    expected = Bounds(expected_lower, expected_upper).minimum(wedge)
                    torch.testing.assert_close(inputs.minimum(parents[0])+bias, expected)

    def test_input_dependent_statistics_are_rejected(self):
        # Check input dependent statistics are rejected.
        with self.assertRaises(ValueError):
            from_module(torch.nn.BatchNorm1d(3))
        with self.assertRaises(ValueError):
            from_module(torch.nn.BatchNorm1d(3, track_running_stats=False).eval())
