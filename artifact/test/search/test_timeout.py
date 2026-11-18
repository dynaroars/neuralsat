from dataclasses import replace
from time import monotonic
from unittest.mock import patch
import unittest
import torch
import neuralsat as ns
from neuralsat.search.bab import run as search
from neuralsat.settings import DEFAULTS


def expire_before_search(task, policy, settings, budget, splits=0):
    # Expire the real search budget after GPU root bounds exist but before branching begins.
    budget.deadline = monotonic()
    return search(task, policy, settings, budget, splits)


class VerificationTimeoutTests(unittest.TestCase):
    # Preserve finite bounds only when every Boolean case has a computed covering bound.
    def setUp(self):
        # Build an unstable GPU rectifier whose feasible region excludes the midpoint witness.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.x = ns.Tensor('x', shape=(1, 1))
        self.network = ns.Network('relu', inputs={'input': (1, 1)}, outputs={'output': (1, 1)},
                                  source=torch.nn.Sequential(torch.nn.ReLU()).cuda())
        self.output = self.network(self.x)
        self.settings = replace(DEFAULTS, slope_iterations=0, branch_iterations=0,
                                intermediate_iterations=0, optimize_intermediate=False)

    def __check(self, formula, batch):
        # Run the public solver with a deterministic deadline at the compiled-case search boundary.
        solver = ns.Solver(settings=replace(self.settings, search_batch_size=batch))
        solver.add(ns.In(self.x, ns.Box(-1, 1)), formula)
        with patch('neuralsat.solver.verification.search', expire_before_search):
            self.assertEqual(solver.check(), 'unknown')
        self.assertEqual(solver.reason_unknown(), 'timeout')
        return solver.lowerbound

    def test_last_compiled_group_retains_bound(self):
        # Preserve the finite root margin when timeout occurs inside the final compiled case group.
        lower = self.__check(ns.All(self.output > .75), 1)
        self.assertTrue(torch.isfinite(lower).all())
        torch.testing.assert_close(lower, lower.new_tensor(-.25))

    def test_uncompiled_cases_require_unbounded_margin(self):
        # Report negative infinity when a later Boolean case has not been compiled or bounded.
        formula = ns.Or(ns.All(self.output > .75), ns.All(self.output > .5))
        lower = self.__check(formula, 1)
        self.assertTrue(torch.isneginf(lower).all())

    def test_compiled_unbounded_groups_require_unbounded_margin(self):
        # Report negative infinity for a later compiled graph group whose root was never bounded.
        other = ns.Network('other', inputs={'input': (1, 1)}, outputs={'output': (1, 1)},
                           source=torch.nn.Sequential(torch.nn.ReLU()).cuda())
        formula = ns.Or(ns.All(self.output > .75), ns.All(other(self.x) > .5))
        lower = self.__check(formula, 2)
        self.assertTrue(torch.isneginf(lower).all())
