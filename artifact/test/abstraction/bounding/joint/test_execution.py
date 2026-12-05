from dataclasses import replace
import unittest
from unittest.mock import patch
import torch
import neuralsat as ns
from artifact.support.joint import fixture
from neuralsat.common.budget import Budget
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.bounding.joint.engine import tighten
from neuralsat.abstraction.bounding.joint.optimizer import optimize
from neuralsat.abstraction.bounding.problems.refinement import unchanged
from neuralsat.compiler import lower_relaxation
from neuralsat.compiler.domains.inference import infer


class JointExecutionTests(unittest.TestCase):
    # Check GR-only routing, objective scopes, child caches, and preservation of existing bounds.
    def test_explicit_objectives_do_not_request_joint_gr(self):
        # Keep ordinary explicit constraints on their existing generic optimization path.
        solver, _, _, _, _, settings = fixture()
        objective = solver.specification.symbols['x'][0, 0]
        problem = lower_relaxation(objective, solver.specification, infer(solver.specification, settings), settings=settings)
        self.assertIs(problem.tightener, unchanged)
        with patch('neuralsat.abstraction.bounding.joint.engine.optimize', side_effect=AssertionError('Unexpected joint GR')):
            solver.optimize(objective)

    def test_gr_joint_bound_and_float32_graph(self):
        # Preserve a feasible GR margin while retaining the preceding CROWN bound in both model dtypes.
        for dtype in ('float32', 'float64'):
            solver, quantity, problem, _, _, settings = fixture(dtype=dtype)
            cache = BoundCache()
            baseline = problem.bound(settings=replace(settings, joint_enabled=False), budget=Budget(None)).upper
            joint = problem.bound(settings=settings, budget=Budget(None), cache=cache).upper
            self.assertTrue((joint <= baseline).all())
            self.assertGreaterEqual(joint.item(), .25-settings.test_tolerance)
            self.assertIn(('optimized', ('joint', problem.output)), cache.tensors)
            self.assertNotIn(('certified', ('joint', problem.output)), cache.tensors)
            self.assertGreater(cache.tensors['beta', ('joint', problem.output), 'unequal'].abs().sum().item(), 0)
            self.assertEqual({family for family, _, _ in cache.resources['joint_families', problem.output]}, set(settings.joint_families))

    def test_batched_objective_scopes_and_fresh_chunk_states(self):
        # Match joint bounds across subproblem chunk sizes while retaining independent class guards per output.
        _, _, problem, values, _, settings = fixture(samples=2)
        values = {name: value.select(torch.zeros(3, device='cuda', dtype=torch.long)) for name, value in values.items()}
        constraints = tuple(condition.repeat(3) for condition in problem.constraints)
        baseline = values[problem.output].upper
        first, second = BoundCache(), BoundCache()
        a = tighten(problem.graph, values, problem.output, constraints, problem.domain, baseline,
                    replace(settings, joint_batch_size=1), Budget(None), first)
        b = tighten(problem.graph, values, problem.output, constraints, problem.domain, baseline,
                    replace(settings, joint_batch_size=3), Budget(None), second)
        torch.testing.assert_close(a, b, atol=settings.test_tolerance, rtol=settings.test_tolerance)
        self.assertTrue((a >= .25-settings.test_tolerance).all())

    def test_infeasible_objective_does_not_constrain_other_outputs(self):
        # Keep an impossible destination transition local to its own output objective.
        solver, quantity, _, _, _, settings = fixture(samples=2)
        y = solver.specification.symbols['y']
        solver.add(ns.In(y, ns.Box([[.5], [-1]], [[1], [0]])))
        specification = solver.specification
        problem = lower_relaxation(quantity, specification, infer(specification, settings), settings=settings)
        result = problem.bound(settings=settings, budget=Budget(None))
        self.assertGreaterEqual(result.upper.flatten()[1].item(), .25-settings.test_tolerance)

    def test_public_bab_and_capacity_fallback(self):
        # Carry joint multiplier state through real child batches and preserve CROWN when the resource cap excludes lifting.
        solver, quantity, problem, _, _, settings = fixture()
        solver.settings = replace(settings, search_splits=3, joint_branch_iterations=5, branch_policy='width')
        result = solver.optimize(quantity)
        self.assertEqual(result.splits, 3)
        self.assertGreaterEqual(result.upperbound.item(), .25-settings.test_tolerance)
        cache = BoundCache()
        limited = problem.bound(settings=replace(settings, joint_max_variables=1), budget=Budget(None), cache=cache)
        self.assertTrue(torch.isfinite(limited.upper).all())
        self.assertIn(('joint_skip', problem.output), cache.resources)
