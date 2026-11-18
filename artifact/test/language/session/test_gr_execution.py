from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.language.applications.global_robustness import Nearby
from neuralsat.settings import DEFAULTS


class GRExecutionTests(unittest.TestCase):
    # Group regression checks for grexecution behavior.
    def setUp(self):
        # Create the fixtures and execution settings used by this group of regression tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.options = {'device': DEFAULTS.device, 'dtype': getattr(torch, DEFAULTS.dtype)}
        model = torch.nn.Sequential(torch.nn.Linear(1, 3, bias=False)).to(**self.options)
        with torch.no_grad():
            model[0].weight.copy_(torch.tensor([[1.], [0.], [-1.]], **self.options))
        model.requires_grad_(False)
        network = ns.Network('classifier', inputs={'input': (1, 1)}, outputs={'scores': (1, 3)}, source=model)
        self.x, self.y = ns.Tensor('x', shape=(1, 1)), ns.Tensor('y', shape=(1, 1))
        self.quantity = ns.GlobalRobustness(network(self.x), network(self.y), source=0, destination=2)
        settings = replace(DEFAULTS, intermediate_iterations=0, slope_iterations=30, branch_iterations=5,
                           search_splits=3, sector_iterations=5)
        self.solver = ns.Solver(timeout=10, settings=settings)
        self.solver.add(ns.In(self.x, ns.Box(-1, 1)), ns.In(self.y, ns.Box(-1, 1)),
                        ns.All(ns.Abs(self.x-self.y) <= 0.25))

    def test_finite_target_and_unrestricted_search(self):
        # Check finite target and unrestricted search.
        target = self.solver.optimize(self.quantity, target=1)
        self.assertEqual(target.reason, 'target')
        self.assertLess(self.solver.upperbound.item(), 1)
        result = self.solver.optimize(self.quantity)
        self.assertGreaterEqual(result.upperbound.item(), 0.25-DEFAULTS.test_tolerance)
        self.assertLess(result.upperbound.item(), 1)
        self.assertLessEqual(result.splits, 3)
        self.solver.push()
        self.solver.add(self.x[0, 0] >= 0)
        with self.assertRaises(RuntimeError):
            _ = self.solver.upperbound
        self.solver.pop()

    def test_timeout_retains_bound_and_target_validation(self):
        # Check timeout retains bound and target validation.
        self.solver.settings = replace(self.solver.settings, timeout=0.00001)
        result = self.solver.optimize(self.quantity)
        self.assertEqual(result.reason, 'timeout')
        self.assertTrue(torch.isfinite(result.upperbound).all())
        self.assertGreaterEqual(result.upperbound.item(), 0.25-DEFAULTS.test_tolerance)
        with self.assertRaises(ValueError):
            self.solver.optimize(self.quantity, target=float('nan'))

    def test_l1_and_l2_constraints_use_shared_reductions(self):
        # Check l1 and l2 constraints use shared reductions.
        for norm in ('l1', 'l2'):
            with self.subTest(norm=norm):
                solver = ns.Solver(timeout=10, settings=self.solver.settings)
                solver.add(ns.In(self.x, ns.Box(-1, 1)), ns.In(self.y, ns.Box(-1, 1)))
                solver.add(Nearby(self.x, self.y, 0.25, norm=norm))
                result = solver.optimize(self.quantity)
                self.assertTrue(torch.isfinite(result.upperbound).all())
                self.assertGreaterEqual(result.upperbound.item(), 0.25-DEFAULTS.test_tolerance)

    def test_disjoint_coupled_domain_has_zero_quantity(self):
        # Check disjoint coupled domain has zero quantity.
        solver = ns.Solver(timeout=10, settings=self.solver.settings)
        solver.add(ns.In(self.x, ns.Box(-1, -0.5)), ns.In(self.y, ns.Box(0.5, 1)))
        solver.add(ns.All(ns.Abs(self.x-self.y) <= 0.25))
        result = solver.optimize(self.quantity)
        self.assertEqual(result.reason, 'empty_domain')
        self.assertEqual(result.upperbound.item(), 0.)
