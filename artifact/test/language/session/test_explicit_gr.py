from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.compiler import lower_relaxation
from neuralsat.compiler.domains.inference import infer
from neuralsat.abstraction.operators.relational.relu import PairedReLU
from neuralsat.settings import DEFAULTS


class ExplicitGRTests(unittest.TestCase):
    # Bound directed robustness using ordinary objectives and editable class constraints.
    def setUp(self):
        # Construct a three-class linear classifier with analytically known transition margins.
        self.settings = replace(DEFAULTS, slope_iterations=150, search_splits=0,
                                sector_iterations=5, quadratic_iterations=5, polynomial_enabled=False)
        self.options = {'device': self.settings.device, 'dtype': getattr(torch, self.settings.dtype)}
        model = torch.nn.Sequential(torch.nn.Linear(1, 3, bias=False)).to(**self.options)
        with torch.no_grad():
            model[0].weight.copy_(torch.tensor([[1.], [0.], [-1.]], **self.options))
        self.model = model.requires_grad_(False)
        network = ns.Network('classifier', inputs={'input': (1, 1)}, outputs={'scores': (1, 3)},
                             source=model.requires_grad_(False))
        self.x, self.y = ns.Tensor('x', shape=(1, 1)), ns.Tensor('y', shape=(1, 1))
        self.scores_x, self.scores_y = network(self.x), network(self.y)

    def test_explicit_constraints_and_modified_destination(self):
        # Recover the directed GR bound and tighten it when an explicit destination margin changes.
        a, b = self.scores_x, self.scores_y
        margin = ns.Min(a[0, 0]-a[0, 1], a[0, 0]-a[0, 2])
        solver = ns.Solver(timeout=20, settings=self.settings)
        solver.add(ns.In(self.x, ns.Box(-1, 1)), ns.In(self.y, ns.Box(-1, 1)),
                   ns.All(ns.Abs(self.x-self.y) <= .25))
        specialized = solver.optimize(ns.GlobalRobustness(a, b, source=0, destination=2)).upperbound.item()
        solver.add(margin >= 0, b[0, 2] >= b[0, 0], b[0, 2] >= b[0, 1])
        plain = solver.optimize(margin, target=.4)
        self.assertEqual(plain.reason, 'target')
        self.assertGreaterEqual(plain.upperbound.item(), .25-DEFAULTS.test_tolerance)
        self.assertLess(abs(plain.upperbound.item()-specialized), .15)
        solver.add(b[0, 2] >= b[0, 1]+.125)
        changed = solver.optimize(margin).upperbound.item()
        self.assertGreaterEqual(changed, .125-DEFAULTS.test_tolerance)
        self.assertLess(changed, .2)
        self.assertLess(changed, plain.upperbound.item())

    def test_explicit_objective_reuses_diffpoly_and_batched_search(self):
        # Pair nonlinear network calls without a GR quantity and retain a valid bound through child batching.
        model = torch.nn.Sequential(torch.nn.ReLU(), self.model[0])
        network = ns.Network('relu_classifier', inputs={'input': (1, 1)}, outputs={'scores': (1, 3)}, source=model)
        a, b = network(self.x), network(self.y)
        margin = ns.Min(a[0, 0]-a[0, 1], a[0, 0]-a[0, 2])
        settings = replace(self.settings, search_splits=3, branch_policy='width', branch_iterations=30)
        solver = ns.Solver(timeout=20, settings=settings)
        solver.add(ns.In(self.x, ns.Box(-1, 1)), ns.In(self.y, ns.Box(-1, 1)),
                   ns.All(ns.Abs(self.x-self.y) <= .25), b[0, 2] >= b[0, 0], b[0, 2] >= b[0, 1])
        specification = solver.specification
        problem = lower_relaxation(margin, specification, infer(specification, settings), settings=settings)
        self.assertTrue(any(isinstance(node.operator, PairedReLU) for node in problem.graph.nodes))
        self.assertFalse(problem.certificates)
        result = solver.optimize(margin)
        self.assertEqual(result.splits, 3)
        self.assertGreaterEqual(result.upperbound.item(), .25-DEFAULTS.test_tolerance)
        self.assertLess(result.upperbound.item(), .5)
