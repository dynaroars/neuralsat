import unittest
import torch
from neuralsat.abstraction import Bounds
from neuralsat.abstraction.operators.linear.differences import Differences
from neuralsat.settings import DEFAULTS


class DifferencesTests(unittest.TestCase):
    # Group regression checks for differences behavior.
    def test_large_class_axis_preserves_combined_objective(self):
        # Check large class axis preserves combined objective.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required; no CPU fallback.')
        options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        values = torch.linspace(-1, 1, 100000, **options)[None]
        operator = Differences(50000)
        bounds = operator.interval(Bounds(values, values))
        expected = values[:, 50000, None] - torch.cat((values[:, :50000], values[:, 50001:]), -1)
        torch.testing.assert_close(bounds.lower, expected)
        torch.testing.assert_close(bounds.upper, expected)
        wedge = torch.ones(1, 2, 99999, **options)
        parent, intercept = operator.backward(wedge, (Bounds(values, values),), None)
        torch.testing.assert_close((parent[0] * values[:, None]).sum(-1) + intercept,
                                   (wedge * expected[:, None]).sum(-1))
