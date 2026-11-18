from dataclasses import replace
from itertools import product
import unittest
import torch
from neuralsat.abstraction.bounding.relational.sector import IncrementalSector
from neuralsat.common.budget import Budget
from neuralsat.settings import DEFAULTS


class SectorTests(unittest.TestCase):
    # Group regression checks for sector behavior.
    def test_batched_residual_certificate_against_all_activation_patterns(self):
        # Check batched residual certificate against all activation patterns.
        options = {'device': DEFAULTS.device, 'dtype': torch.float32}
        first = torch.tensor([[1., -2.], [0.5, 1.]], **options)
        second = torch.tensor([[1., 0., 1., -0.5], [0., 1., -1., 2.]], **options)
        objective = torch.tensor([[1., 0., 0.5, -1., 2., -1.],
                                  [0., -1., 1., 0., -0.5, 1.],
                                  [0., 0., 0., 0., 0., 0.]], **options)
        cap = torch.tensor([[0.1, 0.2]], **options)
        exact = objective.new_zeros(3)
        for pattern in product((0., 1.), repeat=4):
            gates = torch.tensor(pattern, **options)
            a = gates[:2, None]*first
            b = gates[2:, None]*(second[:, :2]+second[:, 2:]@a)
            derivative = objective[:, :2]+objective[:, 2:4]@a+objective[:, 4:]@b
            exact = torch.maximum(exact, (derivative.abs()*cap).sum(-1))
        settings = replace(DEFAULTS, sector_iterations=15)
        sector = IncrementalSector((first, second), objective, cap, settings)
        initial = sector.certificate().detach()
        result = sector.optimize(Budget(None))
        self.assertTrue(torch.isfinite(result.upper).all())
        self.assertTrue((result.upper >= exact.double()-DEFAULTS.test_tolerance).all())
        self.assertTrue((result.upper <= initial+DEFAULTS.test_tolerance).all())
        self.assertLessEqual(result.upper[-1].item(), DEFAULTS.test_tolerance)
