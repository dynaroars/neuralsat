from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS
from artifact.test.search import test_activation
from neuralsat.search.bab import run
from neuralsat.search.policies.fsb import FSB


class ExplorationTests(unittest.TestCase):
    # Check alternative-tree coverage, witness validity, and shared-engine budget accounting.
    def setUp(self):
        # Require GPU execution and short deterministic exploratory frontiers.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, exploration='multi_tree', exploration_trees=2,
                                exploration_rounds=1, exploration_batch_size=2,
                                slope_iterations=3, branch_iterations=5, optimize_intermediate=False)

    def test_optimization_cover_and_split_budget(self):
        # Preserve the exact vector ReLU maximum after exploring and restoring alternative frontiers.
        fixture = test_activation.ActivationTests()
        fixture.setUp()
        options = replace(self.settings, search_splits=6)
        fixture.task.settings = options
        result = run(fixture.task, FSB(), options, fixture.budget)
        self.assertEqual(result.splits, 6)
        torch.testing.assert_close(result.upperbound, fixture.root.upper)

    def test_valid_witness(self):
        # Return a satisfying point from exploration only when it meets the original output predicate.
        network = ns.Network('relu', inputs={'input': (1, 1)}, outputs={'scores': (1, 1)},
                             source=torch.nn.Sequential(torch.nn.ReLU()).cuda())
        x = ns.Tensor('x', shape=(1, 1))
        solver = ns.Solver(timeout=20, settings=self.settings)
        solver.add(ns.In(x, ns.Box(-1, 1)), ns.All(network(x) > .75))
        self.assertEqual(solver.check(), 'sat')
        self.assertGreater(solver.model()['x'].item(), .75)

    def test_constant_difference_proof(self):
        # Verify correlated rectifiers without losing unresolved regions during alternative-tree restoration.
        model = torch.nn.Sequential(torch.nn.Linear(1, 2), torch.nn.ReLU(), torch.nn.Linear(2, 1)).cuda().double()
        with torch.no_grad():
            model[0].weight.fill_(1.)
            model[0].bias.zero_()
            model[2].weight.copy_(torch.tensor([[1., -1.]], device='cuda'))
            model[2].bias.fill_(.1)
        model.requires_grad_(False)
        network = ns.Network('difference', inputs={'input': (1, 1)}, outputs={'scores': (1, 1)}, source=model)
        x = ns.Tensor('x', shape=(1, 1))
        solver = ns.Solver(timeout=20, settings=replace(self.settings, hidden_mining='biccos', search_splits=64))
        solver.add(ns.In(x, ns.Box(-1, 1)), ns.All(network(x) <= 0))
        self.assertEqual(solver.check(), 'unsat')
