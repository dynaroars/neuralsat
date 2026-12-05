from dataclasses import replace
import unittest
import torch
import neuralsat as ns
from neuralsat.settings import DEFAULTS


class NumericOptimizationTests(unittest.TestCase):
    # Verify ordinary objectives and explicit constraints through the public optimization API.
    def setUp(self):
        # Limit small GPU problems to root optimization unless a test explicitly requests branching.
        self.settings = replace(DEFAULTS, slope_iterations=150, search_splits=0)
        self.options = {'device': self.settings.device, 'dtype': getattr(torch, self.settings.dtype)}

    def test_negative_objective_and_finite_target(self):
        # Preserve negative maxima without inheriting the GR quantity's zero floor.
        x = ns.Tensor('x', shape=())
        solver = ns.Solver(timeout=10, settings=self.settings)
        solver.add(ns.In(x, ns.Box(-2, -1)))
        result = solver.optimize(2*x, target=-1)
        self.assertEqual(result.reason, 'target')
        self.assertAlmostEqual(solver.upperbound.item(), -2)
        self.assertEqual(solver.optimize(2*x, target=-3).reason, 'split_limit')

    def test_joint_constraints_and_incremental_change(self):
        # Tighten an affine objective using an explicit cross-input constraint and its later replacement.
        x, y = ns.Tensor('x', shape=()), ns.Tensor('y', shape=())
        solver = ns.Solver(timeout=10, settings=self.settings)
        solver.add(ns.In(x, ns.Box(0, 1)), ns.In(y, ns.Box(0, 1)))
        self.assertAlmostEqual(solver.optimize(x+y).upperbound.item(), 2)
        for limit in (1., .5):
            solver.push()
            solver.add(x+y <= limit)
            upper = solver.optimize(x+y).upperbound.item()
            self.assertGreaterEqual(upper, limit-DEFAULTS.test_tolerance)
            self.assertLess(upper, limit+.05)
            solver.pop()

    def test_equality_and_empty_domain(self):
        # Apply both sides of an equality and report negative infinity for an empty ordinary objective domain.
        x, y = ns.Tensor('x', shape=()), ns.Tensor('y', shape=())
        solver = ns.Solver(timeout=10, settings=self.settings)
        solver.add(ns.In(x, ns.Box(0, 1)), ns.In(y, ns.Box(0, 1)), x+y == 1)
        for objective, optimum in ((x+y, 1), (-(x+y), -1)):
            upper = solver.optimize(objective).upperbound.item()
            self.assertGreaterEqual(upper, optimum-DEFAULTS.test_tolerance)
            self.assertLess(upper, optimum+.05)
        solver.add(x > 2)
        self.assertEqual(solver.optimize(x+y).upperbound.item(), -torch.inf)
        with self.assertRaisesRegex(TypeError, 'real-valued'):
            solver.optimize(x >= 0)

    def test_broadcast_extrema_across_child_batches(self):
        # Preserve feature broadcasting and per-objective bounds while splitting multiple domains in one batch.
        x = ns.Tensor('x', shape=(2, 1))
        values = torch.tensor([[-1., 2.]], **self.options)
        solver = ns.Solver(timeout=10, settings=replace(self.settings, search_splits=3, branch_policy='width'))
        solver.add(ns.In(x, ns.Box(0, 1)))
        for objective, expected in ((ns.Min(x, values, .5), [[-1., .5], [-1., .5]]),
                                    (ns.Max(x, values, .5), [[1., 2.], [1., 2.]])):
            result = solver.optimize(objective)
            self.assertEqual(result.splits, 3)
            torch.testing.assert_close(result.upperbound, torch.tensor([expected], **self.options))

    def test_nonlinear_objective_and_unsupported_assertion(self):
        # Bound a nonlinear output and reject unsupported Boolean conditions instead of discarding them.
        x = ns.Tensor('x', shape=())
        solver = ns.Solver(timeout=10, settings=self.settings)
        solver.add(ns.In(x, ns.Box(-1, 1)))
        self.assertAlmostEqual(solver.optimize(x**2).upperbound.item(), 1)
        solver.add(ns.Or(x < -.5, x > .5))
        with self.assertRaises(NotImplementedError):
            solver.optimize(x)

    def test_extremum_preserves_asymmetric_interval_endpoints(self):
        # Retain feasible endpoint values when center-radius reconstruction would erase the smaller endpoint.
        x = ns.Tensor('x', shape=())
        solver = ns.Solver(timeout=10, settings=replace(self.settings, slope_iterations=0))
        solver.add(ns.In(x, ns.Box(-2**54, 1)))
        self.assertEqual(solver.optimize(ns.Min(x, 2)).upperbound.item(), 1)
        self.assertEqual(solver.optimize(ns.Concat(x.reshape(1), x.reshape(1))[0]).upperbound.item(), 1)

    def test_broadcast_tolerances_remain_explicit_constraints(self):
        # Retain every expanded distance limit when its shape prevents analytical coordinate coupling.
        x, y = ns.Tensor('x', shape=(1,)), ns.Tensor('y', shape=(1,))
        solver = ns.Solver(timeout=10, settings=self.settings)
        solver.add(ns.In(x, ns.Box(0, 1)), ns.In(y, ns.Box(-1, 0)),
                   ns.All(ns.Abs(x-y) <= torch.tensor([[.25], [.125]], **self.options)))
        upper = solver.optimize(x-y).upperbound.item()
        self.assertGreaterEqual(upper, .125-DEFAULTS.test_tolerance)
        self.assertLess(upper, .2)
