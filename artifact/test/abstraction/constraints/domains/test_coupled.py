import unittest
import torch
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.constraints.domains import CoupledDomain, Coupling
from neuralsat.settings import DEFAULTS


class CoupledSupportTests(unittest.TestCase):
    # Group regression checks for coupled support behavior.
    def test_box_distance_polygon_and_missing_wedge(self):
        # Check box distance polygon and missing wedge.
        options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        intervals = {'x': Bounds(torch.tensor([[0.]], **options), torch.tensor([[1.]], **options)),
                     'y': Bounds(torch.tensor([[0.4]], **options), torch.tensor([[0.9]], **options))}
        domain = CoupledDomain((Coupling('x', 'y', torch.tensor(0.1, **options)),))
        a = torch.tensor([[[1.], [-2.], [1.]]], **options)
        b = torch.tensor([[[-2.], [1.], [1.]]], **options)
        expected = torch.tensor([[-1., -1.1, 0.7]], **options)
        torch.testing.assert_close(domain.minimum({'x': a, 'y': b}, intervals), expected)
        torch.testing.assert_close(domain.minimum({'x': a[:, :1]}, intervals), torch.tensor([[0.3]], **options))
        self.assertFalse(domain.empty(intervals))
        intervals['x'] = Bounds(torch.tensor([[-2.]], **options), torch.tensor([[-1.]], **options))
        self.assertTrue(domain.empty(intervals))
