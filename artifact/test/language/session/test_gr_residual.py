from dataclasses import replace
import unittest
from unittest.mock import patch
from neuralsat.abstraction.bounding.polynomial.engine import difference_bound
import torch
import neuralsat as ns
from artifact.support.gr_residual import ResidualClassifier
from neuralsat.settings import DEFAULTS


class ResidualGRTests(unittest.TestCase):
    # Group regression checks for residual grtests behavior.
    def test_residual_model_through_public_solver(self):
        # Check residual model through public solver.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        torch.manual_seed(DEFAULTS.test_seed)
        options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        model = ResidualClassifier().to(**options).eval().requires_grad_(False)
        network = ns.Network('residual', inputs={'x': (1, 2)}, outputs={'scores': (1, 3)}, source=model)
        x, y = ns.Tensor('x', shape=(1, 2)), ns.Tensor('y', shape=(1, 2))
        quantity = ns.GlobalRobustness(network(x), network(y), source=0, destination=1)
        settings = replace(DEFAULTS, slope_iterations=15, intermediate_iterations=0, sector_iterations=10, search_splits=2)
        solver = ns.Solver(settings=settings)
        solver.add(ns.In(x, ns.Box(-1, 1)), ns.In(y, ns.Box(-1, 1)), ns.All(ns.Abs(x-y) <= 0.2))
        with patch("neuralsat.compiler.relaxation.polynomial.difference_bound", wraps=difference_bound) as polynomial:
            result = solver.optimize(quantity)
        self.assertGreater(polynomial.call_count, 0)
        left = torch.rand(1000, 2, **options)*2-1
        right = (left + torch.rand_like(left)*0.4-0.2).clamp(-1, 1)
        a, b = model(left), model(right)
        margins = (a[:, :1]-a[:, 1:]).amin(-1)
        feasible = (margins >= 0) & (b[:, 1, None] >= b).all(-1)
        self.assertTrue(feasible.any())
        self.assertTrue((margins[feasible] <= result.upperbound.item()+DEFAULTS.test_tolerance).all())
